"""Objective evaluation comparing pretrained Emuru baseline vs fine-tuned LoRA pilot."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import jiwer
import numpy as np
import timm
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

from src.models.emuru_wrapper import Emuru, prepare_emuru_image, tight_trim_line_image
from src.training.train_emuru_lora import load_adapter_bundle
from src.transcription.chunked_ocr import ChunkedLocalTrOCR

logger = logging.getLogger("personalscript.evaluate_pilot")

UNSEEN_EVAL_PROMPTS = [
    ("short_prose", "Hello Omar, personal script test."),
    ("medium_prose", "Natural handwriting preserves personal slant and spacing."),
    ("long_prose", "Careful data preparation prevents noisy training targets."),
    ("punctuation", "Wait: is this really written by hand? Yes!"),
    ("numbers", "Sheet 4, Question 2: 0.4 x 0.5 = 0.20"),
    ("unseen_tech", "Autoregressive transformers decode latent visual slices."),
    ("mixed_case", "PersonalScript AI builds Verified Datasets locally."),
    ("everyday", "Please review the summary before starting training."),
]


def _compute_writer_visual_embeddings(image_paths: List[str], device: str = "cuda") -> np.ndarray:
    """Extract normalized ResNet-50 embeddings for visual style similarity (generic ImageNet backbone)."""
    model = timm.create_model("resnet50", pretrained=True, num_classes=0, global_pool="avg").to(device)
    model.eval()
    tfm = transforms.Compose(
        [
            transforms.Resize((64, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    feats = []
    with torch.no_grad():
        for p in image_paths:
            im = Image.open(p).convert("RGB")
            x = tfm(im).unsqueeze(0).to(device)
            emb = model(x)
            emb = torch.nn.functional.normalize(emb, dim=-1)
            feats.append(emb.squeeze(0).cpu().numpy())
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.vstack(feats)


def _mean_cosine_sim(gen_embs: np.ndarray, real_embs: np.ndarray) -> float:
    sims = gen_embs @ real_embs.T
    return float(np.mean(sims))


def evaluate_baseline_vs_pilot(
    cfg: Dict[str, Any],
    test_records: List[Dict[str, Any]],
    style_ref: Dict[str, Any],
    adapter_dir: Path,
    out_dir: Path,
    comp_image_name: str = "pilot_v2_vs_baseline_unseen.png",
) -> Dict[str, Any]:
    """Generate identical unseen prompts on Baseline vs Pilot, compute CER/WER and style similarity."""
    out_dir.mkdir(parents=True, exist_ok=True)
    base_img_dir = out_dir / "baseline_imgs"
    pilot_img_dir = out_dir / "pilot_imgs"
    base_img_dir.mkdir(parents=True, exist_ok=True)
    pilot_img_dir.mkdir(parents=True, exist_ok=True)

    mcfg = cfg["model"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    s_pil = tight_trim_line_image(Image.open(style_ref["image"]))
    s_t = prepare_emuru_image(s_pil)

    prompts = list(UNSEEN_EVAL_PROMPTS)
    for i, rec in enumerate(test_records[:2], start=1):
        prompts.append((f"heldout_test_{i}", rec["text"]))

    # 1. Baseline generation
    base_model, _ = Emuru.from_hf_checkpoint(
        emuru_repo=mcfg["emuru_repo"],
        vae_repo=mcfg["vae_repo"],
        tokenizer_repo=mcfg["tokenizer_repo"],
        t5_base_config=mcfg["t5_base_config"],
    )
    base_model = base_model.to(device)
    base_model.eval()
    base_paths: List[str] = []
    for tag, txt in prompts:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            im = base_model.generate_line(
                style_text=style_ref["text"],
                gen_text=txt,
                style_img=s_t,
                max_new_tokens=176,
            )
        p = base_img_dir / f"{tag}.png"
        im.save(p)
        base_paths.append(str(p))
    del base_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Pilot generation
    pilot_base, _ = Emuru.from_hf_checkpoint(
        emuru_repo=mcfg["emuru_repo"],
        vae_repo=mcfg["vae_repo"],
        tokenizer_repo=mcfg["tokenizer_repo"],
        t5_base_config=mcfg["t5_base_config"],
    )
    pilot_model = load_adapter_bundle(pilot_base, adapter_dir, device=device)
    pilot_paths: List[str] = []
    for tag, txt in prompts:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            im = pilot_model.generate_line(
                style_text=style_ref["text"],
                gen_text=txt,
                style_img=s_t,
                max_new_tokens=176,
            )
        p = pilot_img_dir / f"{tag}.png"
        im.save(p)
        pilot_paths.append(str(p))
    del pilot_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Text correctness via chunked local TrOCR-large
    ocr = ChunkedLocalTrOCR("microsoft/trocr-large-handwritten", device=device)
    base_ocr = ocr.transcribe_lines(base_paths, chunk_batch_size=8)
    pilot_ocr = ocr.transcribe_lines(pilot_paths, chunk_batch_size=8)
    ocr.unload()

    gt_texts = [t for _, t in prompts]
    base_hyps = [x["text"] if x["text"] else " " for x in base_ocr]
    pilot_hyps = [x["text"] if x["text"] else " " for x in pilot_ocr]

    base_cer = float(jiwer.cer(gt_texts, base_hyps))
    base_wer = float(jiwer.wer(gt_texts, base_hyps))
    pilot_cer = float(jiwer.cer(gt_texts, pilot_hyps))
    pilot_wer = float(jiwer.wer(gt_texts, pilot_hyps))

    # 4. Visual style similarity against held-out real Omar test lines
    real_test_paths = [r["image"] for r in test_records[:20]]
    real_embs = _compute_writer_visual_embeddings(real_test_paths, device=device)
    base_embs = _compute_writer_visual_embeddings(base_paths, device=device)
    pilot_embs = _compute_writer_visual_embeddings(pilot_paths, device=device)

    base_sim = _mean_cosine_sim(base_embs, real_embs)
    pilot_sim = _mean_cosine_sim(pilot_embs, real_embs)

    # 5. Side-by-side comparison grid
    grid_w = 1320
    row_h = 190
    canvas = Image.new("RGB", (grid_w, 48 + row_h * len(prompts)), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((10, 8), f"Baseline vs Pilot LoRA Comparison | Style ref ({style_ref['source_pdf']} p{style_ref['page']}): {style_ref['text']}", fill="black", font=font)
    s_disp = s_pil.convert("RGB").crop((0, 0, min(s_pil.width, 600), 64))
    canvas.paste(s_disp, (10, 22))

    # Shift prompts below header
    canvas = Image.new("RGB", (grid_w, 100 + row_h * len(prompts)), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), f"Style ref ({style_ref['source_pdf']} p{style_ref['page']}): {style_ref['text']}", fill="black", font=font)
    canvas.paste(s_disp, (10, 24))

    per_prompt = []
    for i, ((tag, gt), bp, pp, bo, po) in enumerate(zip(prompts, base_paths, pilot_paths, base_ocr, pilot_ocr)):
        y = 98 + i * row_h
        b_im = Image.open(bp).convert("RGB")
        p_im = Image.open(pp).convert("RGB")
        draw.text((10, y), f"[{tag}] TARGET: {gt}", fill="black", font=font)
        draw.text((10, y + 16), f"BASELINE (OCR: {bo['text']} | w={b_im.width})", fill="darkred", font=font)
        canvas.paste(b_im.crop((0, 0, min(b_im.width, 1280), 64)), (10, y + 32))
        draw.text((10, y + 100), f"PILOT LoRA (OCR: {po['text']} | w={p_im.width})", fill="darkgreen", font=font)
        canvas.paste(p_im.crop((0, 0, min(p_im.width, 1280), 64)), (10, y + 116))
        draw.line([(0, y + row_h - 2), (grid_w, y + row_h - 2)], fill=(210, 210, 210), width=1)
        per_prompt.append(
            {
                "tag": tag,
                "target": gt,
                "baseline_ocr": bo["text"],
                "baseline_cer": round(float(jiwer.cer(gt, bo["text"] or " ")), 4),
                "baseline_width": b_im.width,
                "pilot_ocr": po["text"],
                "pilot_cer": round(float(jiwer.cer(gt, po["text"] or " ")), 4),
                "pilot_width": p_im.width,
            }
        )

    comp_path = Path(cfg["paths"]["outputs_dir"]) / "comparisons" / comp_image_name
    comp_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(comp_path)

    metrics = {
        "num_eval_prompts": len(prompts),
        "num_real_test_refs": len(real_test_paths),
        "baseline_cer": round(base_cer, 4),
        "baseline_wer": round(base_wer, 4),
        "pilot_cer": round(pilot_cer, 4),
        "pilot_wer": round(pilot_wer, 4),
        "baseline_resnet50_cosine_sim": round(base_sim, 4),
        "pilot_resnet50_cosine_sim": round(pilot_sim, 4),
        "similarity_metric_limitation": "Uses ImageNet-pretrained ResNet-50 embeddings rather than a dedicated forensic writer-ID model; measures coarse visual/stroke similarity and background cleanliness.",
        "comparison_image": str(comp_path),
        "per_prompt": per_prompt,
    }
    (out_dir / "pilot_eval_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
