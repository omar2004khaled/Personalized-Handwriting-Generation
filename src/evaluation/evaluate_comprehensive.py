"""Comprehensive 40-prompt evaluation across all models with 3 complementary writer-similarity metrics."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import jiwer
import numpy as np
import timm
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

from src.generation.line_generator import build_clean_style_pool
from src.handwriting_extraction.v4_cleaner import clean_and_whiten_line_v4
from src.models.emuru_wrapper import Emuru, prepare_emuru_image, tight_trim_line_image
from src.training.train_emuru_lora import detect_generation_collapse, load_adapter_bundle
from src.transcription.chunked_ocr import ChunkedLocalTrOCR

logger = logging.getLogger("personalscript.evaluate_comprehensive")


def build_40_eval_prompts(test_records: List[Dict[str, Any]]) -> List[Tuple[str, str, str]]:
    """Build 40 deterministic evaluation prompts across 8 categories."""
    prompts: List[Tuple[str, str, str]] = [
        # 5 Short prose
        ("short_prose", "short_01", "Hello Omar, personal script test."),
        ("short_prose", "short_02", "Keep handwriting natural and readable."),
        ("short_prose", "short_03", "Verified pairs improve local models."),
        ("short_prose", "short_04", "Clean data preserves personal style."),
        ("short_prose", "short_05", "Simple lines help measure progress."),
        # 5 Medium prose
        ("medium_prose", "med_01", "Consistent spacing makes handwritten notes easy to follow."),
        ("medium_prose", "med_02", "Each sample undergoes local quality inspection first."),
        ("medium_prose", "med_03", "Removing ruled lines protects crossing pen strokes cleanly."),
        ("medium_prose", "med_04", "Gradual adaptation balances readability with style."),
        ("medium_prose", "med_05", "Model checkpoints save progress at regular intervals."),
        # 6 Long prose (44-68 chars)
        ("long_prose", "long_01", "Careful data preparation prevents noisy training targets."),
        ("long_prose", "long_02", "Natural handwriting preserves slant and consistent spacing."),
        ("long_prose", "long_03", "Please review the summary before running final training."),
        ("long_prose", "long_04", "Copies of the updated records must be written back to disk."),
        ("long_prose", "long_05", "Horizontal partitioning spreads queries across worker nodes."),
        ("long_prose", "long_06", "Autoregressive decoders predict sequential visual patches smoothly."),
        # 6 Numbers
        ("numbers", "num_01", "Sheet 4, Question 2: 0.4 x 0.5 = 0.20"),
        ("numbers", "num_02", "Page 18 has 250 lines and 12 sections."),
        ("numbers", "num_03", "Student ID 22010962 scored 98 out of 100."),
        ("numbers", "num_04", "Step 50 reached 0.679 loss in 10 minutes."),
        ("numbers", "num_05", "There are 36 held-out test lines across 23 files."),
        ("numbers", "num_06", "Version 4 combined 593 existing and recovered samples."),
        # 5 Punctuation
        ("punctuation", "punct_01", "Wait: is this really written by hand? Yes!"),
        ("punctuation", "punct_02", "Notice: commas, colons, and quotes match."),
        ("punctuation", "punct_03", "Why? Because clean data—not guesswork—wins!"),
        ("punctuation", "punct_04", "Abort: discard the uncommitted changes; rollback."),
        ("punctuation", "punct_05", "Read-only cache (local): zero uploads, 100% safe."),
        # 5 Mixed case
        ("mixed_case", "mix_01", "PersonalScript AI builds Verified Datasets locally."),
        ("mixed_case", "mix_02", "Emuru LoRA trains on RTX 3060 Windows GPU."),
        ("mixed_case", "mix_03", "TrOCR Large evaluates Character Error Rate accurately."),
        ("mixed_case", "mix_04", "Strict Two-Phase Locking prevents Dirty Reads."),
        ("mixed_case", "mix_05", "GitHub pushes exclude Private PDFs and Checkpoints."),
        # 4 Unseen phrases
        ("unseen_phrases", "unseen_01", "Morning coffee cools beside open engineering notebooks."),
        ("unseen_phrases", "unseen_02", "Thunderstorms rolled swiftly across quiet desert valleys."),
        ("unseen_phrases", "unseen_03", "Blue ink dries slowly on textured cotton paper."),
        ("unseen_phrases", "unseen_04", "Careful verification turns rough scans into reliable gold."),
    ]
    # 4 Held-out test lines from unseen source documents
    held_sorted = sorted(test_records, key=lambda r: len(r["text"]))
    picks = []
    if len(held_sorted) >= 4:
        indices = [0, len(held_sorted) // 3, (2 * len(held_sorted)) // 3, len(held_sorted) - 1]
        picks = [held_sorted[i] for i in indices]
    else:
        picks = held_sorted
    seen = set()
    h_idx = 0
    for rec in picks + held_sorted:
        t = rec["text"].strip()
        if t in seen:
            continue
        seen.add(t)
        h_idx += 1
        prompts.append(("heldout_test", f"heldout_{h_idx:02d}", t))
        if h_idx >= 4:
            break
    return prompts


def _compute_backbone_embeddings(model_name: str, image_paths: List[str], device: str = "cuda") -> np.ndarray:
    model = timm.create_model(model_name, pretrained=True, num_classes=0, global_pool="avg").to(device)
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


def _compute_slant_and_stroke_features(image_paths: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Compute [ink_ratio, mean_stroke_px, y_center, y_spread] AND 8-bin Sobel stroke-angle histogram."""
    geom_vecs = []
    slant_hists = []
    for p in image_paths:
        arr = np.asarray(Image.open(p).convert("L"), dtype=np.uint8)
        dark = (arr < 185).astype(np.uint8)
        ink_ratio = float(dark.mean())
        if dark.sum() < 12:
            geom_vecs.append([0.0, 0.0, 0.5, 0.0])
            slant_hists.append(np.ones(8, dtype=np.float32) / 8.0)
            continue

        dist = cv2.distanceTransform(dark, cv2.DIST_L2, 3)
        stroke_w = float(2.0 * np.mean(dist[dark > 0]))
        ys, _ = np.where(dark > 0)
        y_center = float(np.mean(ys) / max(1, arr.shape[0]))
        y_spread = float(np.std(ys) / max(1, arr.shape[0]))
        geom_vecs.append([ink_ratio, stroke_w, y_center, y_spread])

        gx = cv2.Sobel(arr.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(arr.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        mask = mag > 25.0
        if np.any(mask):
            angles = (np.arctan2(gy[mask], gx[mask]) % np.pi)
            hist, _ = np.histogram(angles, bins=8, range=(0.0, np.pi), weights=mag[mask])
            norm = float(np.linalg.norm(hist))
            slant_hists.append((hist / max(norm, 1e-6)).astype(np.float32))
        else:
            slant_hists.append(np.ones(8, dtype=np.float32) / np.sqrt(8.0))

    return np.array(geom_vecs, dtype=np.float32), np.vstack(slant_hists)


def _compare_writer_distributions(
    gen_geom: np.ndarray,
    gen_slant: np.ndarray,
    real_geom: np.ndarray,
    real_slant: np.ndarray,
) -> Dict[str, float]:
    r_mean = real_geom.mean(axis=0)
    r_std = np.maximum(real_geom.std(axis=0), np.array([0.01, 0.35, 0.04, 0.03], dtype=np.float32))
    g_mean = gen_geom.mean(axis=0)
    z_dist = float(np.mean(np.abs(g_mean - r_mean) / r_std))
    geom_sim = float(np.exp(-0.5 * z_dist))

    r_s_mean = real_slant.mean(axis=0)
    r_s_mean /= max(float(np.linalg.norm(r_s_mean)), 1e-6)
    g_s_mean = gen_slant.mean(axis=0)
    g_s_mean /= max(float(np.linalg.norm(g_s_mean)), 1e-6)
    slant_cos = float(np.dot(r_s_mean, g_s_mean))

    return {
        "real_ink_ratio": round(float(r_mean[0]), 4),
        "gen_ink_ratio": round(float(g_mean[0]), 4),
        "real_stroke_px": round(float(r_mean[1]), 2),
        "gen_stroke_px": round(float(g_mean[1]), 2),
        "real_y_center": round(float(r_mean[2]), 3),
        "gen_y_center": round(float(g_mean[2]), 3),
        "stroke_geom_sim": round(geom_sim, 4),
        "slant_hist_cosine_sim": round(slant_cos, 4),
    }


def _load_eval_model(cfg: Dict[str, Any], adapter_path: Optional[Path], merge_lora: bool, device: str) -> Emuru:
    from peft import PeftModel

    mcfg = cfg["model"]
    model, _ = Emuru.from_hf_checkpoint(
        emuru_repo=mcfg["emuru_repo"],
        vae_repo=mcfg["vae_repo"],
        tokenizer_repo=mcfg["tokenizer_repo"],
        t5_base_config=mcfg["t5_base_config"],
    )
    model.T5 = model.T5.to(dtype=torch.bfloat16)
    if adapter_path is not None:
        peft_t5 = PeftModel.from_pretrained(model.T5, str(adapter_path / "t5_lora"), is_trainable=False)
        model.T5 = peft_t5.merge_and_unload() if merge_lora else peft_t5
        heads = torch.load(adapter_path / "emuru_heads.pt", map_location="cpu", weights_only=True)
        model.vae_to_t5.load_state_dict(heads["vae_to_t5"])
        model.t5_to_vae.load_state_dict(heads["t5_to_vae"])
        model.sos.load_state_dict(heads["sos"])
    model = model.to(device)
    model.set_training(model, False)
    return model


def _render_eval_grid(
    prompts_slice: List[Tuple[str, str, str]],
    slice_offset: int,
    results_by_model: Dict[str, List[Dict[str, Any]]],
    model_order: List[str],
    style_ref: Dict[str, Any],
    style_pil: Image.Image,
    real_test_refs: List[Dict[str, Any]],
    out_path: Path,
    part_label: str,
) -> None:
    grid_w = 1420
    header_h = 190
    row_h = 56 + 78 * len(model_order)
    canvas = Image.new("RGB", (grid_w, header_h + row_h * len(prompts_slice)), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    draw.text((10, 8), f"40-Prompt Evaluation Comparison ({part_label}) | Models: {', '.join(model_order)}", fill="black", font=font)
    draw.text((10, 26), f"Style Ref ({style_ref['source_pdf']} p{style_ref['page']}): {style_ref['text']}", fill="navy", font=font)
    canvas.paste(style_pil.convert("RGB").crop((0, 0, min(style_pil.width, 620), 64)), (10, 42))

    draw.text((660, 26), "Real Held-Out Handwriting References (test.jsonl):", fill=(90, 40, 0), font=font)
    for j, rref in enumerate(real_test_refs[:2]):
        rim = Image.open(rref["image"]).convert("RGB")
        draw.text((660, 42 + j * 74), f"REAL: {rref['text'][:70]}", fill=(90, 40, 0), font=font)
        canvas.paste(rim.crop((0, 0, min(rim.width, 740), 64)), (660, 56 + j * 74))
    draw.line([(0, header_h - 4), (grid_w, header_h - 4)], fill="black", width=2)

    palette = {
        "baseline": "darkred",
        "pilot_v2": (160, 95, 0),
        "pilot_v3": "darkblue",
        "emuru_v4": "darkgreen",
    }

    for local_i, (cat, tag, gt) in enumerate(prompts_slice):
        global_i = slice_offset + local_i
        y0 = header_h + local_i * row_h
        draw.text((10, y0 + 2), f"[{global_i+1:02d}/40 | {cat} | {tag}] TARGET: {gt}", fill="black", font=font)
        for m_idx, mkey in enumerate(model_order):
            row = results_by_model[mkey][global_i]
            ym = y0 + 20 + m_idx * 78
            flags = []
            if row["is_blank"]:
                flags.append("BLANK")
            elif row["is_stripe_collapse"]:
                flags.append("STRIPE")
            elif row["is_truncated"]:
                flags.append("TRUNC")
            elif row["is_runaway"]:
                flags.append("MAXLEN")
            else:
                flags.append("OK")
            hdr = (
                f"{mkey.upper()} | CER={row['cer']:.3f} | w={row['width_px']}px | {'/'.join(flags)} | "
                f"{row['latency_sec']:.2f}s | OCR: {row['ocr_text']}"
            )
            draw.text((10, ym), hdr[:175], fill=palette.get(mkey, "black"), font=font)
            im = Image.open(row["image_path"]).convert("RGB")
            canvas.paste(im.crop((0, 0, min(im.width, grid_w - 20), 64)), (10, ym + 13))
        draw.line([(0, y0 + row_h - 2), (grid_w, y0 + row_h - 2)], fill=(210, 210, 210), width=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def run_comprehensive_40_eval(
    cfg: Dict[str, Any],
    val_records: List[Dict[str, Any]],
    test_records: List[Dict[str, Any]],
    model_specs: List[Tuple[str, Optional[Path], bool]],
    out_dir: Path,
    comp_dir: Path,
    max_new_tokens: int = 232,
) -> Dict[str, Any]:
    """Run fair 40-prompt benchmark across arbitrary model list: (name, adapter_dir_or_none, merge_lora)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    comp_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    pool = build_clean_style_pool(val_records, max_pool=5)
    style_ref = pool[0]
    style_pil = tight_trim_line_image(Image.open(style_ref["image"]))
    clean_s, _ = clean_and_whiten_line_v4(np.asarray(style_pil.convert("L"), dtype=np.uint8))
    style_tensor = prepare_emuru_image(Image.fromarray(clean_s).convert("RGB"))

    prompts = build_40_eval_prompts(test_records)
    results_by_model: Dict[str, List[Dict[str, Any]]] = {}
    vram_by_model: Dict[str, Dict[str, float]] = {}

    for mname, adapter_dir, merge_lora in model_specs:
        logger.info("Running 40-prompt generation for %s (merge_lora=%s)...", mname, merge_lora)
        model = _load_eval_model(cfg, adapter_dir, merge_lora=merge_lora, device=device)
        img_dir = out_dir / f"{mname}_imgs"
        img_dir.mkdir(parents=True, exist_ok=True)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        m_rows: List[Dict[str, Any]] = []
        for cat, tag, txt in prompts:
            t0 = time.perf_counter()
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                gen_im = model.generate_line(
                    style_text=style_ref["text"],
                    gen_text=txt,
                    style_img=style_tensor,
                    max_new_tokens=max_new_tokens,
                )
            dt = time.perf_counter() - t0
            p = img_dir / f"{tag}.png"
            gen_im.save(p)
            cst = detect_generation_collapse(gen_im, max_new_tokens=max_new_tokens)
            expected_min_w = max(80, int(0.45 * 17.5 * len(txt)))
            is_truncated = bool((not cst["is_blank"]) and (gen_im.width < expected_min_w) and len(txt) >= 18)
            m_rows.append(
                {
                    "model": mname,
                    "category": cat,
                    "tag": tag,
                    "target": txt,
                    "image_path": str(p),
                    "latency_sec": round(dt, 3),
                    "is_truncated": is_truncated,
                    **cst,
                }
            )

        p_alloc = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
        p_res = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
        vram_by_model[mname] = {"peak_vram_allocated_mib": p_alloc, "peak_vram_reserved_mib": p_res}
        results_by_model[mname] = m_rows
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Shared TrOCR-large OCR evaluation
    ocr = ChunkedLocalTrOCR("microsoft/trocr-large-handwritten", device=device)
    for mname, _, _ in model_specs:
        paths = [r["image_path"] for r in results_by_model[mname]]
        ocr_out = ocr.transcribe_lines(paths, chunk_batch_size=8)
        for row, o in zip(results_by_model[mname], ocr_out):
            hyp = o["text"] if o["text"] else " "
            row["ocr_text"] = o["text"]
            row["ocr_conf"] = o["conf_mean"]
            row["cer"] = round(float(jiwer.cer(row["target"], hyp)), 4)
            row["wer"] = round(float(jiwer.wer(row["target"], hyp)), 4)
    ocr.unload()

    # Multi-metric visual writer similarity vs all 36 held-out real Omar test lines
    real_paths = [r["image"] for r in test_records if Path(r["image"]).exists()]
    real_res = _compute_backbone_embeddings("resnet50", real_paths, device=device)
    real_cnx = _compute_backbone_embeddings("convnext_tiny", real_paths, device=device)
    real_geom, real_slant = _compute_slant_and_stroke_features(real_paths)

    summaries: Dict[str, Any] = {}
    for mname, _, merge_lora in model_specs:
        rows = results_by_model[mname]
        mpaths = [r["image_path"] for r in rows]
        gts = [r["target"] for r in rows]
        hyps = [r["ocr_text"] if r["ocr_text"] else " " for r in rows]

        g_res = _compute_backbone_embeddings("resnet50", mpaths, device=device)
        g_cnx = _compute_backbone_embeddings("convnext_tiny", mpaths, device=device)
        g_geom, g_slant = _compute_slant_and_stroke_features(mpaths)
        phys_detail = _compare_writer_distributions(g_geom, g_slant, real_geom, real_slant)

        by_cat = {}
        for c in sorted({r["category"] for r in rows}):
            sub = [r for r in rows if r["category"] == c]
            by_cat[c] = {
                "count": len(sub),
                "cer": round(float(jiwer.cer([x["target"] for x in sub], [x["ocr_text"] or " " for x in sub])), 4),
                "wer": round(float(jiwer.wer([x["target"] for x in sub], [x["ocr_text"] or " " for x in sub])), 4),
                "completion_rate": round(sum(1 for x in sub if x["completed_naturally"]) / len(sub), 4),
                "collapse_rate": round(sum(1 for x in sub if x["is_collapsed"]) / len(sub), 4),
                "truncation_rate": round(sum(1 for x in sub if x["is_truncated"]) / len(sub), 4),
            }

        lats = [r["latency_sec"] for r in rows]
        summaries[mname] = {
            "merged_lora_inference": merge_lora,
            "overall_cer": round(float(jiwer.cer(gts, hyps)), 4),
            "overall_wer": round(float(jiwer.wer(gts, hyps)), 4),
            "completion_rate": round(sum(1 for r in rows if r["completed_naturally"]) / len(rows), 4),
            "blank_rate": round(sum(1 for r in rows if r["is_blank"]) / len(rows), 4),
            "collapse_rate": round(sum(1 for r in rows if r["is_collapsed"]) / len(rows), 4),
            "truncation_rate": round(sum(1 for r in rows if r["is_truncated"]) / len(rows), 4),
            "mean_latency_sec": round(float(np.mean(lats)), 3),
            "median_latency_sec": round(float(np.median(lats)), 3),
            **vram_by_model[mname],
            "resnet50_cosine_sim": round(float(np.mean(g_res @ real_res.T)), 4),
            "convnext_tiny_cosine_sim": round(float(np.mean(g_cnx @ real_cnx.T)), 4),
            **phys_detail,
            "by_category": by_cat,
        }

    # Render 4 crisp 10-prompt grids
    model_order = [m for m, _, _ in model_specs]
    comp_paths = {}
    for p_idx in range(4):
        s, e = p_idx * 10, (p_idx + 1) * 10
        cp = comp_dir / f"eval40_part{p_idx + 1}.png"
        _render_eval_grid(
            prompts[s:e],
            s,
            results_by_model,
            model_order,
            style_ref,
            style_pil,
            test_records[:2],
            cp,
            f"Part {p_idx + 1}/4: Prompts {s+1}-{e}",
        )
        comp_paths[f"part{p_idx + 1}"] = str(cp)

    report = {
        "style_reference": {
            "id": style_ref["id"],
            "source_pdf": style_ref["source_pdf"],
            "page": style_ref["page"],
            "text": style_ref["text"],
            "trimmed_width_px": style_pil.width,
        },
        "eval_settings": {
            "num_prompts": len(prompts),
            "num_real_heldout_refs": len(real_paths),
            "max_new_tokens": max_new_tokens,
            "ocr_model": "microsoft/trocr-large-handwritten",
            "writer_similarity_methods": [
                "resnet50_cosine_sim (ImageNet coarse texture)",
                "convnext_tiny_cosine_sim (modern hierarchical stroke/feature similarity)",
                "4D stroke geometry + 8-bin Sobel stroke-slant histogram cosine similarity",
            ],
        },
        "summary": summaries,
        "comparison_images": comp_paths,
        "per_prompt": results_by_model,
    }
    (out_dir / "eval40_metrics_all_models.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
