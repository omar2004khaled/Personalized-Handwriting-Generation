"""Fair 3-way evaluation comparing Original Emuru, Pilot v2, and Pilot v3."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import jiwer
import numpy as np
import timm
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

from src.models.emuru_wrapper import Emuru, prepare_emuru_image, tight_trim_line_image
from src.training.train_emuru_lora import (
    detect_generation_collapse,
    load_adapter_bundle,
    select_clean_style_ref_v3,
)
from src.transcription.chunked_ocr import ChunkedLocalTrOCR

logger = logging.getLogger("personalscript.evaluate_three_models")


def build_eval_prompts(test_records: List[Dict[str, Any]]) -> List[Tuple[str, str, str]]:
    """Build 16 prompts across 6 required categories: (category, tag, text)."""
    prompts: List[Tuple[str, str, str]] = [
        ("short_prose", "short_prose_1", "Hello Omar, personal script test."),
        ("short_prose", "short_prose_2", "Keep handwriting natural and readable."),
        ("short_prose", "short_prose_3", "Verified pairs improve local models."),
        ("long_prose", "long_prose_1", "Careful data preparation prevents noisy training targets."),
        ("long_prose", "long_prose_2", "Natural handwriting preserves slant and consistent spacing."),
        ("long_prose", "long_prose_3", "Please review the summary before running final training."),
        ("numbers", "numbers_1", "Sheet 4, Question 2: 0.4 x 0.5 = 0.20"),
        ("numbers", "numbers_2", "Page 18 has 250 lines and 12 sections."),
        ("numbers", "numbers_3", "Student ID 22010962 scored 98 out of 100."),
        ("punctuation", "punctuation_1", "Wait: is this really written by hand? Yes!"),
        ("punctuation", "punctuation_2", "Notice: commas, colons, and quotes match."),
        ("mixed_case", "mixed_case_1", "PersonalScript AI builds Verified Datasets locally."),
        ("mixed_case", "mixed_case_2", "Emuru LoRA trains on RTX 3060 Windows GPU."),
    ]
    # Select 3 distinct held-out test records spanning short/medium/long lengths
    held_sorted = sorted(test_records, key=lambda r: len(r["text"]))
    picks = []
    if held_sorted:
        picks.append(held_sorted[0])
    if len(held_sorted) >= 3:
        picks.append(held_sorted[len(held_sorted) // 2])
    if len(held_sorted) >= 2:
        picks.append(held_sorted[-1])
    seen_t = set()
    idx_h = 0
    for rec in picks + held_sorted:
        t = rec["text"].strip()
        if t in seen_t:
            continue
        seen_t.add(t)
        idx_h += 1
        prompts.append(("heldout_test", f"heldout_test_{idx_h}", t))
        if idx_h >= 3:
            break
    return prompts


def _compute_resnet_embeddings(image_paths: List[str], device: str = "cuda") -> np.ndarray:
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
            emb = model(tfm(im).unsqueeze(0).to(device))
            emb = torch.nn.functional.normalize(emb, dim=-1)
            feats.append(emb.squeeze(0).cpu().numpy())
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.vstack(feats)


def _compute_stroke_geometry(image_paths: List[str]) -> np.ndarray:
    """Extract normalized 4D physical stroke geometry: [ink_ratio, mean_stroke_px, y_center_norm, y_spread_norm]."""
    vecs = []
    for p in image_paths:
        arr = np.asarray(Image.open(p).convert("L"), dtype=np.uint8)
        dark = (arr < 185).astype(np.uint8)
        ink_ratio = float(dark.mean())
        if dark.sum() < 10:
            vecs.append([0.0, 0.0, 0.5, 0.0])
            continue
        dist = cv2.distanceTransform(dark, cv2.DIST_L2, 3)
        stroke_w = float(2.0 * np.mean(dist[dark > 0]))
        ys, _ = np.where(dark > 0)
        y_center = float(np.mean(ys) / max(1, arr.shape[0]))
        y_spread = float(np.std(ys) / max(1, arr.shape[0]))
        vecs.append([ink_ratio, stroke_w, y_center, y_spread])
    return np.array(vecs, dtype=np.float32)


def _stroke_distribution_similarity(gen_geom: np.ndarray, real_geom: np.ndarray) -> Tuple[float, Dict[str, float]]:
    """Compare mean generated stroke feature vector against real held-out stroke distribution."""
    r_mean = real_geom.mean(axis=0)
    r_std = np.maximum(real_geom.std(axis=0), np.array([0.01, 0.35, 0.04, 0.03], dtype=np.float32))
    g_mean = gen_geom.mean(axis=0)
    z_dist = float(np.mean(np.abs(g_mean - r_mean) / r_std))
    sim = float(np.exp(-0.5 * z_dist))
    summary = {
        "real_ink_ratio": round(float(r_mean[0]), 4),
        "gen_ink_ratio": round(float(g_mean[0]), 4),
        "real_stroke_px": round(float(r_mean[1]), 2),
        "gen_stroke_px": round(float(g_mean[1]), 2),
        "real_y_center": round(float(r_mean[2]), 3),
        "gen_y_center": round(float(g_mean[2]), 3),
        "stroke_geom_sim": round(sim, 4),
    }
    return sim, summary


def _run_model_generation(
    model_name: str,
    model: Emuru,
    prompts: List[Tuple[str, str, str]],
    style_ref: Dict[str, Any],
    style_tensor: torch.Tensor,
    img_out_dir: Path,
    max_new_tokens: int = 224,
    device: str = "cuda",
) -> Tuple[List[Dict[str, Any]], float, float]:
    img_out_dir.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    rows = []
    for cat, tag, txt in prompts:
        t0 = time.perf_counter()
        with torch.inference_mode():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                gen_im = model.generate_line(
                    style_text=style_ref["text"],
                    gen_text=txt,
                    style_img=style_tensor,
                    max_new_tokens=max_new_tokens,
                )
        dt = time.perf_counter() - t0
        p = img_out_dir / f"{tag}.png"
        gen_im.save(p)
        cst = detect_generation_collapse(gen_im, max_new_tokens=max_new_tokens)
        rows.append(
            {
                "model": model_name,
                "category": cat,
                "tag": tag,
                "target": txt,
                "image_path": str(p),
                "latency_sec": round(dt, 3),
                **cst,
            }
        )

    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
    peak_res = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
    return rows, peak_alloc, peak_res


def _render_comparison_sheet(
    prompts: List[Tuple[str, str, str]],
    results_by_model: Dict[str, List[Dict[str, Any]]],
    style_ref: Dict[str, Any],
    style_pil: Image.Image,
    real_test_refs: List[Dict[str, Any]],
    out_path: Path,
    title_suffix: str = "",
) -> None:
    grid_w = 1360
    header_h = 210
    row_h = 266
    canvas = Image.new("RGB", (grid_w, header_h + row_h * len(prompts)), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    draw.text(
        (10, 8),
        f"3-Way Handwriting Comparison: Original Emuru vs Pilot v2 vs Pilot v3 {title_suffix}",
        fill="black",
        font=font,
    )
    draw.text(
        (10, 26),
        f"Shared Style Ref ({style_ref['source_pdf']} p{style_ref['page']}): {style_ref['text']}",
        fill="navy",
        font=font,
    )
    canvas.paste(style_pil.convert("RGB").crop((0, 0, min(style_pil.width, 600), 64)), (10, 42))

    # Paste 2 real held-out test handwriting samples on right side of header & bottom strip of header
    draw.text((640, 26), "Real Held-Out Handwriting References (splits_v3/test.jsonl):", fill=(90, 40, 0), font=font)
    for j, rref in enumerate(real_test_refs[:2]):
        rim = Image.open(rref["image"]).convert("RGB")
        rx, ry = 640, 42 + j * 82
        draw.text((rx, ry), f"REAL: {rref['text'][:70]}", fill=(90, 40, 0), font=font)
        canvas.paste(rim.crop((0, 0, min(rim.width, 700), 64)), (rx, ry + 14))
    if len(real_test_refs) >= 3:
        r3 = real_test_refs[2]
        r3im = Image.open(r3["image"]).convert("RGB")
        draw.text((10, 114), f"REAL: {r3['text'][:75]}", fill=(90, 40, 0), font=font)
        canvas.paste(r3im.crop((0, 0, min(r3im.width, 600), 64)), (10, 130))
    draw.line([(0, header_h - 4), (grid_w, header_h - 4)], fill="black", width=2)

    colors = {"baseline": "darkred", "pilot_v2": (160, 100, 0), "pilot_v3": "darkgreen"}
    labels = {"baseline": "ORIG EMURU", "pilot_v2": "PILOT v2", "pilot_v3": "PILOT v3"}

    for idx, (cat, tag, gt) in enumerate(prompts):
        y0 = header_h + idx * row_h
        draw.text((10, y0 + 2), f"[{cat} | {tag}] TARGET: {gt}", fill="black", font=font)
        for m_i, mkey in enumerate(["baseline", "pilot_v2", "pilot_v3"]):
            row = results_by_model[mkey][idx]
            ym = y0 + 20 + m_i * 80
            flag = "BLANK" if row["is_blank"] else ("STRIPE" if row["is_stripe_collapse"] else ("MAXLEN" if row["is_runaway"] else "OK"))
            hdr = (
                f"{labels[mkey]} | CER={row['cer']:.3f} | w={row['width_px']}px | {flag} | "
                f"{row['latency_sec']:.2f}s | OCR: {row['ocr_text']}"
            )
            draw.text((10, ym), hdr[:170], fill=colors[m_i] if isinstance(colors, list) else colors[mkey], font=font)
            im = Image.open(row["image_path"]).convert("RGB")
            canvas.paste(im.crop((0, 0, min(im.width, grid_w - 20), 64)), (10, ym + 14))
        draw.line([(0, y0 + row_h - 2), (grid_w, y0 + row_h - 2)], fill=(210, 210, 210), width=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def run_three_way_evaluation(
    cfg: Dict[str, Any],
    val_records: List[Dict[str, Any]],
    test_records: List[Dict[str, Any]],
    pilot_v2_adapter: Path,
    pilot_v3_adapter: Path,
    out_dir: Path,
    comp_dir: Path,
    max_new_tokens: int = 224,
) -> Dict[str, Any]:
    """Run fair sequential 3-way evaluation across Baseline, Pilot v2, and Pilot v3."""
    out_dir.mkdir(parents=True, exist_ok=True)
    comp_dir.mkdir(parents=True, exist_ok=True)

    mcfg = cfg["model"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    style_ref = select_clean_style_ref_v3(val_records)
    style_pil = tight_trim_line_image(Image.open(style_ref["image"]))
    style_tensor = prepare_emuru_image(style_pil)
    prompts = build_eval_prompts(test_records)

    model_specs = [
        ("baseline", None),
        ("pilot_v2", pilot_v2_adapter),
        ("pilot_v3", pilot_v3_adapter),
    ]

    results_by_model: Dict[str, List[Dict[str, Any]]] = {}
    vram_by_model: Dict[str, Dict[str, float]] = {}

    for mkey, adapter_path in model_specs:
        logger.info("Generating 16 prompts for %s...", mkey)
        model, _ = Emuru.from_hf_checkpoint(
            emuru_repo=mcfg["emuru_repo"],
            vae_repo=mcfg["vae_repo"],
            tokenizer_repo=mcfg["tokenizer_repo"],
            t5_base_config=mcfg["t5_base_config"],
        )
        if adapter_path is not None:
            model = load_adapter_bundle(model, adapter_path, device=device)
        else:
            model.T5 = model.T5.to(dtype=torch.bfloat16)
            model = model.to(device)
            model.eval()

        rows, p_alloc, p_res = _run_model_generation(
            model_name=mkey,
            model=model,
            prompts=prompts,
            style_ref=style_ref,
            style_tensor=style_tensor,
            img_out_dir=out_dir / f"{mkey}_imgs",
            max_new_tokens=max_new_tokens,
            device=device,
        )
        results_by_model[mkey] = rows
        vram_by_model[mkey] = {"peak_vram_allocated_mib": p_alloc, "peak_vram_reserved_mib": p_res}
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Single shared TrOCR-large pass across all models
    ocr = ChunkedLocalTrOCR("microsoft/trocr-large-handwritten", device=device)
    for mkey in ("baseline", "pilot_v2", "pilot_v3"):
        paths = [r["image_path"] for r in results_by_model[mkey]]
        ocr_out = ocr.transcribe_lines(paths, chunk_batch_size=8)
        for row, o in zip(results_by_model[mkey], ocr_out):
            hyp = o["text"] if o["text"] else " "
            row["ocr_text"] = o["text"]
            row["ocr_conf"] = o["conf_mean"]
            row["cer"] = round(float(jiwer.cer(row["target"], hyp)), 4)
            row["wer"] = round(float(jiwer.wer(row["target"], hyp)), 4)
    ocr.unload()

    # Writer similarity: ResNet-50 embeddings + 4D stroke geometry against all 36 held-out test records
    real_paths = [r["image"] for r in test_records if Path(r["image"]).exists()]
    real_res_emb = _compute_resnet_embeddings(real_paths, device=device)
    real_geom = _compute_stroke_geometry(real_paths)

    model_summaries: Dict[str, Any] = {}
    for mkey in ("baseline", "pilot_v2", "pilot_v3"):
        rows = results_by_model[mkey]
        mpaths = [r["image_path"] for r in rows]
        gts = [r["target"] for r in rows]
        hyps = [r["ocr_text"] if r["ocr_text"] else " " for r in rows]

        gen_res_emb = _compute_resnet_embeddings(mpaths, device=device)
        res_cos = float(np.mean(gen_res_emb @ real_res_emb.T))
        gen_geom = _compute_stroke_geometry(mpaths)
        geom_sim, geom_detail = _stroke_distribution_similarity(gen_geom, real_geom)

        # Category breakdown
        cats = sorted({r["category"] for r in rows})
        by_cat = {}
        for c in cats:
            sub = [r for r in rows if r["category"] == c]
            c_gts = [r["target"] for r in sub]
            c_hyps = [r["ocr_text"] if r["ocr_text"] else " " for r in sub]
            by_cat[c] = {
                "count": len(sub),
                "cer": round(float(jiwer.cer(c_gts, c_hyps)), 4),
                "wer": round(float(jiwer.wer(c_gts, c_hyps)), 4),
                "completion_rate": round(sum(1 for r in sub if r["completed_naturally"]) / len(sub), 4),
                "collapse_rate": round(sum(1 for r in sub if r["is_collapsed"]) / len(sub), 4),
            }

        lats = [r["latency_sec"] for r in rows]
        model_summaries[mkey] = {
            "overall_cer": round(float(jiwer.cer(gts, hyps)), 4),
            "overall_wer": round(float(jiwer.wer(gts, hyps)), 4),
            "completion_rate": round(sum(1 for r in rows if r["completed_naturally"]) / len(rows), 4),
            "blank_rate": round(sum(1 for r in rows if r["is_blank"]) / len(rows), 4),
            "stripe_rate": round(sum(1 for r in rows if r["is_stripe_collapse"]) / len(rows), 4),
            "collapse_rate": round(sum(1 for r in rows if r["is_collapsed"]) / len(rows), 4),
            "mean_latency_sec": round(float(np.mean(lats)), 3),
            "median_latency_sec": round(float(np.median(lats)), 3),
            **vram_by_model[mkey],
            "resnet50_cosine_sim": round(res_cos, 4),
            **geom_detail,
            "by_category": by_cat,
        }

    # Render full sheet + 2 legible half-sheets
    full_comp = comp_dir / "baseline_vs_pilot_v2_vs_pilot_v3.png"
    part1_comp = comp_dir / "baseline_vs_pilot_v2_vs_pilot_v3_part1.png"
    part2_comp = comp_dir / "baseline_vs_pilot_v2_vs_pilot_v3_part2.png"

    _render_comparison_sheet(prompts, results_by_model, style_ref, style_pil, test_records[:3], full_comp, "(All 16 Prompts)")
    half = len(prompts) // 2
    p1_res = {k: v[:half] for k, v in results_by_model.items()}
    p2_res = {k: v[half:] for k, v in results_by_model.items()}
    _render_comparison_sheet(prompts[:half], p1_res, style_ref, style_pil, test_records[:3], part1_comp, "(Part 1/2: Prompts 1-8)")
    _render_comparison_sheet(prompts[half:], p2_res, style_ref, style_pil, test_records[:3], part2_comp, "(Part 2/2: Prompts 9-16)")

    report = {
        "style_reference": {
            "id": style_ref["id"],
            "source_pdf": style_ref["source_pdf"],
            "page": style_ref["page"],
            "text": style_ref["text"],
            "trimmed_width_px": style_pil.width,
        },
        "eval_settings": {
            "max_new_tokens": max_new_tokens,
            "num_prompts": len(prompts),
            "num_real_heldout_refs": len(real_paths),
            "ocr_model": "microsoft/trocr-large-handwritten",
            "ocr_limitation": "TrOCR-large can occasionally confuse uncommon cursive ligatures or domain tokens even on human-readable script; numeric CER on synthetic noise stripes reflects repetitive decoder tokens.",
            "similarity_limitation": "ResNet-50 uses ImageNet features (not trained for writer verification) and sensitivity to ink/background clean-ness; paired 4D stroke-geometry distribution distance measures physical ink ratio, stroke thickness, and baseline spread explicitly.",
        },
        "summary": model_summaries,
        "comparison_images": {
            "full": str(full_comp),
            "part1": str(part1_comp),
            "part2": str(part2_comp),
        },
        "per_prompt": results_by_model,
    }
    (out_dir / "eval_metrics_all_models.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
