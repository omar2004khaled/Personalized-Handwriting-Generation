"""Chunked multi-pass local handwriting OCR with math/uncertainty flagging."""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import jiwer
import numpy as np
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

logger = logging.getLogger("personalscript.chunked_ocr")

HALLUCINATION_PHRASES = (
    "not logged in",
    "what links here",
    "this article has multiple",
    "upload file",
    "create account",
    "related changes",
    "helplearn",
    "community portal",
    "recent changes",
    "permanent link",
)

MATH_SYMBOL_RE = re.compile(r"[=<>+\*/\^\\\[\]\{\}\|]")
FUNC_NOTATION_RE = re.compile(r"\b[A-Za-z]\s*\(\s*[A-Za-z0-9,\s]+\s*\)")


def pad_chunk_for_trocr(chunk_pil: Image.Image, pad_x: int = 16, pad_y: int = 24) -> Image.Image:
    """Pad a single line chunk with clean white borders to avoid distortion in 384x384 ViT."""
    rgb = chunk_pil.convert("RGB")
    out = Image.new("RGB", (rgb.width + 2 * pad_x, rgb.height + 2 * pad_y), (255, 255, 255))
    out.paste(rgb, (pad_x, pad_y))
    return out


def split_line_for_ocr(
    pil_img: Image.Image,
    max_chunk_w: int = 460,
    target_chunk_w: int = 360,
    min_chunk_w: int = 140,
) -> List[Image.Image]:
    """Split wide h64 line images at inter-word white valleys so TrOCR never crushes long lines."""
    gray = pil_img.convert("L")
    arr = np.asarray(gray, dtype=np.uint8)
    h, w = arr.shape
    if w <= max_chunk_w:
        return [pad_chunk_for_trocr(gray)]

    col_ink = (arr < 200).sum(axis=0)
    # Find white gap midpoints (runs of >= 6 zero-ink columns)
    gaps: List[Tuple[int, int]] = []  # (mid_x, gap_len)
    in_gap = False
    gs = 0
    for x in range(w):
        if col_ink[x] == 0:
            if not in_gap:
                in_gap = True
                gs = x
        else:
            if in_gap:
                gl = x - gs
                if gl >= 6:
                    gaps.append(((gs + x) // 2, gl))
                in_gap = False

    split_points = [0]
    cursor = 0
    while (w - cursor) > max_chunk_w:
        ideal = cursor + target_chunk_w
        lo = cursor + min_chunk_w
        hi = min(w - min_chunk_w, cursor + max_chunk_w)
        cands = [g for g in gaps if lo <= g[0] <= hi]
        if cands:
            # Prefer gap closest to ideal target width, breaking ties by wider gap
            best = min(cands, key=lambda g: (abs(g[0] - ideal), -g[1]))
            split_x = best[0]
        else:
            # Fallback to lowest-ink column near ideal if no pure zero-ink gap exists
            win_lo = max(lo, ideal - 60)
            win_hi = min(hi, ideal + 60)
            if win_lo >= win_hi:
                break
            split_x = win_lo + int(np.argmin(col_ink[win_lo:win_hi]))
        split_points.append(split_x)
        cursor = split_x
    split_points.append(w)

    chunks: List[Image.Image] = []
    for a, b in zip(split_points[:-1], split_points[1:]):
        if (b - a) < 16:
            continue
        sub = gray.crop((a, 0, b, h))
        chunks.append(pad_chunk_for_trocr(sub))
    return chunks if chunks else [pad_chunk_for_trocr(gray)]


def detect_math_or_uncertainty(
    text: str,
    conf_mean: float,
    conf_min: float,
    agreement: Optional[float] = None,
) -> Dict[str, Any]:
    """Flag mathematical notation, hallucinations, and OCR uncertainty."""
    cleaned = " ".join((text or "").strip().split())
    low = cleaned.lower()

    is_hallucination = any(p in low for p in HALLUCINATION_PHRASES)
    alpha_cnt = sum(c.isalpha() for c in cleaned)
    digit_sym_cnt = sum((c.isdigit() or c in "=<>+*/^\\()[]{}") for c in cleaned)
    non_ascii_cnt = sum(ord(c) > 127 for c in cleaned)
    total_non_space = max(1, len(cleaned.replace(" ", "")))

    has_math_ops = bool(MATH_SYMBOL_RE.search(cleaned)) or bool(FUNC_NOTATION_RE.search(cleaned))
    high_digit_ratio = (digit_sym_cnt / float(total_non_space)) >= 0.25
    is_equation = has_math_ops or high_digit_ratio

    low_conf = conf_mean < 0.72 or conf_min < 0.58
    low_agree = agreement is not None and agreement < 0.80
    is_uncertain = is_hallucination or low_conf or low_agree or non_ascii_cnt > 0 or alpha_cnt < 6

    if is_hallucination or len(cleaned) < 6 or alpha_cnt < 4:
        bucket = "uncertain_or_noisy"
    elif is_equation:
        bucket = "equation_or_math"
    elif not is_uncertain:
        bucket = "prose_priority"
    else:
        bucket = "prose_needs_review"

    return {
        "cleaned_text": cleaned,
        "is_equation": is_equation,
        "is_hallucination": is_hallucination,
        "is_uncertain": is_uncertain,
        "ocr_bucket": bucket,
    }


def compute_dual_ocr_agreement(text_a: str, text_b: str) -> float:
    """Compute normalized character agreement in [0, 1] between two OCR hypotheses."""
    a = " ".join((text_a or "").strip().split())
    b = " ".join((text_b or "").strip().split())
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    cer = float(jiwer.cer(a, b))
    return round(max(0.0, min(1.0, 1.0 - cer)), 4)


class ChunkedLocalTrOCR:
    """Local chunked TrOCR runner designed for 6 GB VRAM (one model in VRAM at a time)."""

    def __init__(self, model_repo: str, device: str = "cuda") -> None:
        self.model_repo = model_repo
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        logger.info("Loading local TrOCR %s on %s (%s)...", model_repo, self.device, self.dtype)
        self.processor = TrOCRProcessor.from_pretrained(model_repo)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_repo, torch_dtype=self.dtype).to(self.device)
        self.model.eval()

    def unload(self) -> None:
        """Release GPU memory before loading another model."""
        del self.model
        del self.processor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def _infer_chunks(self, chunk_imgs: List[Image.Image], max_new_tokens: int = 48) -> List[Tuple[str, float]]:
        pixel_values = self.processor(images=chunk_imgs, return_tensors="pt").pixel_values.to(
            device=self.device, dtype=self.dtype
        )
        outputs = self.model.generate(
            pixel_values,
            max_new_tokens=max_new_tokens,
            return_dict_in_generate=True,
            output_scores=True,
        )
        texts = self.processor.batch_decode(outputs.sequences, skip_special_tokens=True)

        confs: List[float] = []
        if outputs.scores:
            transition_scores = self.model.compute_transition_scores(
                outputs.sequences, outputs.scores, normalize_logits=True
            )
            pad_id = self.processor.tokenizer.pad_token_id
            eos_id = self.processor.tokenizer.eos_token_id
            gen_tokens = outputs.sequences[:, 1:]
            for i in range(len(chunk_imgs)):
                probs = []
                for j in range(min(len(transition_scores[i]), len(gen_tokens[i]))):
                    tok_id = int(gen_tokens[i, j].item())
                    if tok_id in (pad_id, eos_id):
                        break
                    lp = float(transition_scores[i, j].item())
                    if np.isfinite(lp):
                        probs.append(float(np.exp(lp)))
                confs.append(round(float(np.mean(probs)) if probs else 0.0, 4))
        else:
            confs = [0.0] * len(chunk_imgs)
        return [(t.strip(), c) for t, c in zip(texts, confs)]

    def transcribe_lines(
        self,
        image_paths: List[str],
        chunk_batch_size: int = 16,
    ) -> List[Dict[str, Any]]:
        """Transcribe full lines by chunking at word gaps and reassembling in reading order."""
        all_chunks: List[Image.Image] = []
        line_chunk_ranges: List[Tuple[int, int]] = []
        for p in image_paths:
            pil = Image.open(p)
            chunks = split_line_for_ocr(pil)
            s = len(all_chunks)
            all_chunks.extend(chunks)
            line_chunk_ranges.append((s, len(all_chunks)))

        chunk_results: List[Tuple[str, float]] = []
        for i in range(0, len(all_chunks), chunk_batch_size):
            chunk_results.extend(self._infer_chunks(all_chunks[i : i + chunk_batch_size]))

        results: List[Dict[str, Any]] = []
        for s, e in line_chunk_ranges:
            sub = chunk_results[s:e]
            joined = " ".join(t for t, _ in sub if t).strip()
            joined = " ".join(joined.split())
            confs = [c for _, c in sub]
            results.append(
                {
                    "text": joined,
                    "conf_mean": round(float(np.mean(confs)) if confs else 0.0, 4),
                    "conf_min": round(float(np.min(confs)) if confs else 0.0, 4),
                    "num_chunks": len(sub),
                }
            )
        return results
