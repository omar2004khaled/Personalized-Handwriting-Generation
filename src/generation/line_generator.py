"""Personalized Emuru handwriting line generator with natural variation and collapse-retry."""

from __future__ import annotations

import json
import logging
import random
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from peft import PeftModel
from PIL import Image

from src.handwriting_extraction.v4_cleaner import clean_and_whiten_line_v4
from src.models.emuru_wrapper import Emuru, prepare_emuru_image, tight_trim_line_image
from src.training.train_emuru_lora import detect_generation_collapse

logger = logging.getLogger("personalscript.line_generator")


def wrap_paragraph_text(text: str, max_chars: int = 52) -> List[Dict[str, Any]]:
    """Wrap arbitrary multi-paragraph text into line descriptors preserving paragraphs."""
    items: List[Dict[str, Any]] = []
    paras = [p.strip() for p in text.replace("\r\n", "\n").split("\n\n") if p.strip()]
    for p_idx, para in enumerate(paras):
        # Preserve explicit single line breaks inside a paragraph if present
        sub_blocks = [b.strip() for b in para.split("\n") if b.strip()]
        for b_idx, blk in enumerate(sub_blocks):
            wrapped = textwrap.wrap(blk, width=max_chars, break_long_words=False, break_on_hyphens=True)
            if not wrapped:
                wrapped = [blk]
            for l_idx, line in enumerate(wrapped):
                items.append(
                    {
                        "text": line,
                        "is_para_start": (b_idx == 0 and l_idx == 0 and p_idx > 0),
                    }
                )
    return items


def build_clean_style_pool(records: List[Dict[str, Any]], max_pool: int = 12) -> List[Dict[str, Any]]:
    """Select a diverse pool of crisp, unboxed Omar style references matched cleanly to writing scale."""
    bad_chars = set("[]\"'=<>+*/\\{}()")
    scored: List[Tuple[float, Dict[str, Any]]] = []
    fallback_scored: List[Tuple[float, Dict[str, Any]]] = []
    for r in records:
        txt = (r.get("text") or "").strip()
        p = Path(r.get("image") or "")
        if not p.exists() or not (14 <= len(txt) <= 36) or "unstable" in txt.lower():
            continue
        if any(ch in bad_chars for ch in txt) or any(c.isdigit() for c in txt):
            continue
        im = tight_trim_line_image(Image.open(p))
        if not (340 <= im.width <= 760):
            continue
        g = np.asarray(im.convert("L"), dtype=np.uint8)
        bg_white = float((g > 230).mean())
        ink = float((g < 175).mean())
        if ink < 0.03:
            continue
        max_row_dark = float((g < 175).mean(axis=1).max())
        bottom_band_dark = float((g[-4:, :] < 175).mean())
        fallback_score = float(r.get("ocr_confidence", 0.5)) + 1.0 * bg_white + 2.0 * min(ink, 0.12)
        fallback_scored.append((fallback_score, r))
        if max_row_dark > 0.42 or bottom_band_dark > 0.08:
            continue
        px_per_char = im.width / float(max(len(txt), 1))
        if not (17.5 <= px_per_char <= 25.0):
            continue
        score = fallback_score
        scored.append((score, r))
    scored.sort(key=lambda x: x[0], reverse=True)
    fallback_scored.sort(key=lambda x: x[0], reverse=True)
    chosen = scored if scored else fallback_scored
    return [r for _, r in chosen[:max_pool]] if chosen else records[:1]


class PersonalizedHandwritingGenerator:
    """Loads Emuru + merged LoRA adapter and generates verified personalized handwriting lines."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        adapter_dir: Optional[Path] = None,
        style_records: Optional[List[Dict[str, Any]]] = None,
        device: str = "cuda",
        merge_lora: bool = True,
        seed: int = 42,
        consistent_style: bool = True,
    ) -> None:
        self.cfg = cfg
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.rng = random.Random(seed)
        self.consistent_style = consistent_style
        mcfg = cfg["model"]

        base_model, _ = Emuru.from_hf_checkpoint(
            emuru_repo=mcfg["emuru_repo"],
            vae_repo=mcfg["vae_repo"],
            tokenizer_repo=mcfg["tokenizer_repo"],
            t5_base_config=mcfg["t5_base_config"],
        )
        base_model.T5 = base_model.T5.to(dtype=torch.bfloat16)

        if adapter_dir is not None and Path(adapter_dir).exists():
            adapter_dir = Path(adapter_dir)
            peft_t5 = PeftModel.from_pretrained(base_model.T5, str(adapter_dir / "t5_lora"), is_trainable=False)
            if merge_lora:
                # Merge LoRA weights directly into T5 linear layers for ~2x faster inference
                base_model.T5 = peft_t5.merge_and_unload()
                logger.info("Merged LoRA weights from %s for accelerated inference.", adapter_dir)
            else:
                base_model.T5 = peft_t5
            heads = torch.load(adapter_dir / "emuru_heads.pt", map_location="cpu", weights_only=True)
            base_model.vae_to_t5.load_state_dict(heads["vae_to_t5"])
            base_model.t5_to_vae.load_state_dict(heads["t5_to_vae"])
            base_model.sos.load_state_dict(heads["sos"])

        self.model = base_model.to(self.device)
        self.model.set_training(self.model, False)

        # Prepare clean style pool
        if style_records is None:
            for sp_name in ("splits_v4", "splits_v3", "splits"):
                vp = Path(cfg["paths"]["processed_dir"]) / sp_name / "val.jsonl"
                if vp.exists():
                    style_records = [json.loads(l) for l in vp.read_text(encoding="utf-8").splitlines() if l.strip()]
                    break
        if not style_records:
            raise RuntimeError("No verified style reference records found.")
        self.style_pool = build_clean_style_pool(style_records, max_pool=10)
        self._style_cache: List[Tuple[str, torch.Tensor]] = []
        for srec in self.style_pool:
            im = tight_trim_line_image(Image.open(srec["image"]))
            clean_g, _ = clean_and_whiten_line_v4(np.asarray(im.convert("L"), dtype=np.uint8))
            st_tensor = prepare_emuru_image(Image.fromarray(clean_g).convert("RGB"))
            self._style_cache.append((srec["text"], st_tensor))

    @torch.inference_mode()
    def generate_line_image(
        self,
        text: str,
        line_index: int = 0,
        max_new_tokens: int = 232,
        max_retries: int = 2,
    ) -> Tuple[Image.Image, Dict[str, Any]]:
        """Generate a clean white-background handwriting line with natural style variation and collapse guard."""
        best_im: Optional[Image.Image] = None
        best_stats: Dict[str, Any] = {}

        for attempt in range(max_retries + 1):
            # Keep one matched-scale clean style ref across a page on attempt 0; vary on retry
            base_idx = 0 if self.consistent_style else line_index
            idx = (base_idx + attempt) % len(self._style_cache)
            s_txt, s_tensor = self._style_cache[idx]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device == "cuda")):
                im = self.model.generate_line(
                    style_text=s_txt,
                    gen_text=text,
                    style_img=s_tensor,
                    max_new_tokens=max_new_tokens,
                )
            cst = detect_generation_collapse(im, max_new_tokens=max_new_tokens)
            needs_retry = bool(
                cst["is_collapsed"]
                or cst.get("ink_ratio", 0.0) < 0.015
                or im.width < max(96, int(len(text) * 10))
            )
            if not needs_retry:
                best_im = im
                best_stats = {**cst, "attempt": attempt, "style_text": s_txt}
                break
            best_im = im
            best_stats = {**cst, "attempt": attempt, "style_text": s_txt}

        assert best_im is not None
        # Light background whitening keeps handwriting strokes transparent/crisp when composited onto notebook paper
        cleaned_g, _ = clean_and_whiten_line_v4(np.asarray(best_im.convert("L"), dtype=np.uint8))
        return Image.fromarray(cleaned_g).convert("RGB"), best_stats

    def generate_document_lines(
        self,
        text: str,
        max_chars_per_line: int = 52,
        max_new_tokens: int = 232,
    ) -> List[Dict[str, Any]]:
        """Wrap arbitrary text and generate all handwritten line images sequentially."""
        wrapped = wrap_paragraph_text(text, max_chars=max_chars_per_line)
        outputs: List[Dict[str, Any]] = []
        for idx, item in enumerate(wrapped):
            im, stats = self.generate_line_image(item["text"], line_index=idx, max_new_tokens=max_new_tokens)
            outputs.append(
                {
                    "text": item["text"],
                    "is_para_start": item["is_para_start"],
                    "image": im,
                    "stats": stats,
                }
            )
        return outputs
