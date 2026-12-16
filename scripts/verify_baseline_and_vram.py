"""Phase 3 verification: Emuru checkpoint load, VAE reconstruction, zero-shot baseline, and 6 GB VRAM 5-step LoRA smoke test."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import configure_environment, load_config, set_seed, setup_logging

configure_environment(load_config())

import torch
from huggingface_hub import hf_hub_download
from peft import LoraConfig, get_peft_model
from torchvision.transforms import functional as TF

from src.models.emuru_wrapper import Emuru, build_training_canvas, prepare_emuru_image


def compute_psnr(orig: np.ndarray, recon: np.ndarray) -> float:
    mse = float(np.mean((orig.astype(np.float32) - recon.astype(np.float32)) ** 2))
    if mse < 1e-8:
        return 99.0
    return 10.0 * math.log10((255.0 ** 2) / mse)


def run_vae_check(model: Emuru, sample_lines: List[Dict[str, Any]], out_path: Path) -> Dict[str, Any]:
    """Encode & decode 4 real Omar lines through frozen emuru_vae and measure PSNR."""
    rows = []
    psnrs = []
    for item in sample_lines[:4]:
        pil_orig = Image.open(item["image"]).convert("RGB")
        t = prepare_emuru_image(pil_orig).unsqueeze(0).to(model.device)
        with torch.no_grad():
            z = model.vae.encode(t.float()).latent_dist.mean
            rec = model.vae.decode(z).sample.clamp(-1.0, 1.0)
        rec_pil = TF.to_pil_image(((rec[0].detach().cpu() + 1.0) / 2.0).clamp(0.0, 1.0)).convert("RGB")
        orig_np = np.asarray(
            pil_orig.resize(rec_pil.size, Image.Resampling.LANCZOS) if pil_orig.size != rec_pil.size else pil_orig
        )
        psnr = compute_psnr(orig_np, np.asarray(rec_pil))
        psnrs.append(psnr)
        rows.append((pil_orig, rec_pil, psnr, Path(item["image"]).name))

    max_w = max(r[0].width for r in rows)
    canvas = Image.new("RGB", (max_w + 260, len(rows) * 148 + 24), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((10, 4), "Emuru VAE Reconstruction Check on Omar's Extracted Lines (Top=Input, Bottom=VAE Recon)", fill="black", font=font)
    for i, (orig_im, rec_im, psnr, fname) in enumerate(rows):
        y = 24 + i * 148
        canvas.paste(orig_im, (10, y))
        canvas.paste(rec_im, (10, y + 68))
        draw.text((max_w + 20, y + 30), f"{fname}\nPSNR: {psnr:.2f} dB", fill="navy", font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return {"mean_psnr_db": round(float(np.mean(psnrs)), 2), "min_psnr_db": round(float(np.min(psnrs)), 2)}


def main() -> None:
    cfg = load_config()
    configure_environment(cfg)
    set_seed(cfg["seed"])
    logger = setup_logging(cfg, "phase3_verify")

    paths = cfg["paths"]
    mcfg = cfg["model"]
    scfg = cfg["training_smoke_test"]
    out_dir = Path(paths["outputs_dir"]) / "baseline"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load usable lines manifest (fallback to extracted_lines.jsonl)
    usable_manifest = Path(paths["manifests_dir"]) / "usable_lines.jsonl"
    lines_manifest = usable_manifest if usable_manifest.exists() else (Path(paths["manifests_dir"]) / "extracted_lines.jsonl")
    if not lines_manifest.exists():
        raise FileNotFoundError(f"Missing {lines_manifest}. Run Phase 2 first.")
    all_lines = [json.loads(l) for l in lines_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]

    def _is_valid_text_line(rec: Dict[str, Any]) -> bool:
        txt = (rec.get("text_ocr") or "").strip()
        if len(txt) < 12:
            return False
        # Filter known TrOCR blank-image Wikipedia hallucinations
        bad_phrases = (
            "Not logged in",
            "What links here",
            "This article has multiple",
            "Upload file",
            "Create account",
            "HelpLearn",
            "Community portal",
            "Recent changes",
        )
        if any(b.lower() in txt.lower() for b in bad_phrases):
            return False
        if not (240 <= rec.get("width_h64", 0) <= 1050):
            return False
        return True

    high_conf = [r for r in all_lines if r.get("category") in ("english_prose_high_conf", "needs_review") and _is_valid_text_line(r)]
    high_conf.sort(key=lambda x: x.get("ocr_confidence", 0.0), reverse=True)
    if len(high_conf) < 4:
        high_conf = [r for r in all_lines if _is_valid_text_line(r)][:6]
    if len(high_conf) < 2:
        raise RuntimeError("Not enough valid extracted text lines with OCR text for Phase 3 baseline check.")

    logger.info("Loading Emuru checkpoint from %s ...", mcfg["emuru_repo"])
    t_load0 = time.time()
    model, load_info = Emuru.from_hf_checkpoint(
        emuru_repo=mcfg["emuru_repo"],
        vae_repo=mcfg["vae_repo"],
        tokenizer_repo=mcfg["tokenizer_repo"],
        t5_base_config=mcfg["t5_base_config"],
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    logger.info("Model loaded to %s in %.1fs", device, time.time() - t_load0)

    # Check A: VAE Reconstruction
    vae_stats = run_vae_check(model, high_conf[:4], out_dir / "vae_recon_check.png")
    logger.info("VAE reconstruction stats: %s", vae_stats)

    # Check B: Baseline Inference (Official sample + Zero-shot on Omar style)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    official_sample_path = hf_hub_download(repo_id=mcfg["emuru_repo"], filename="sample.png")
    official_style_img = prepare_emuru_image(Image.open(official_sample_path))
    t_inf0 = time.time()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
        official_gen = model.generate_line(
            style_text='THE JOLLY IS "U"',
            gen_text="PersonalScript AI test.",
            style_img=official_style_img,
            max_new_tokens=144,
        )
    official_sec = time.time() - t_inf0
    official_gen.save(out_dir / "emuru_official_sample.png")
    logger.info("Official sample inference done in %.2fs -> %s", official_sec, official_gen.size)

    style_ref = high_conf[0]
    style_ref2 = high_conf[min(1, len(high_conf) - 1)]
    test_prompts = [
        ("short", style_ref, "Hello Omar, testing baseline."),
        ("long", style_ref, "Machine learning systems require careful data preparation."),
        ("punct", style_ref2, "Wait: is it 100% accurate? Yes!"),
        ("numbers", style_ref2, "Sheet 4, Question 2: 0.4 x 0.5 = 0.20"),
        ("unseen", style_ref, "Autoregressive handwriting synthesis works well."),
    ]

    gen_panels = []
    inf_times = []
    for tag, ref, prompt in test_prompts:
        s_img = prepare_emuru_image(Image.open(ref["image"]))
        t0 = time.time()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            gen_im = model.generate_line(
                style_text=ref["text_ocr"],
                gen_text=prompt,
                style_img=s_img,
                max_new_tokens=160,
            )
        dt = time.time() - t0
        inf_times.append(dt)
        gen_path = out_dir / f"emuru_zeroshot_{tag}.png"
        gen_im.save(gen_path)
        gen_panels.append((tag, ref["text_ocr"], prompt, Image.open(ref["image"]).convert("RGB"), gen_im, dt))
        logger.info("Zero-shot [%s] in %.2fs | size=%s", tag, dt, gen_im.size)

    inf_peak_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0

    # Build comparison grid
    grid_w = max(900, max(g[4].width for g in gen_panels) + 40)
    grid = Image.new("RGB", (grid_w, 40 + len(gen_panels) * 165), "white")
    draw = ImageDraw.Draw(grid)
    font = ImageFont.load_default()
    draw.text((10, 8), "Phase 3 Emuru Pretrained Zero-Shot Baseline (Conditioned on Omar's Extracted Lines)", fill="black", font=font)
    for i, (tag, stxt, gtxt, s_pil, g_pil, dt) in enumerate(gen_panels):
        y = 36 + i * 165
        draw.text((10, y), f"[{tag} | {dt:.2f}s] Style OCR: {stxt[:80]}", fill="gray", font=font)
        grid.paste(s_pil.crop((0, 0, min(s_pil.width, grid_w - 20), 64)), (10, y + 16))
        draw.text((10, y + 84), f"Prompt: {gtxt}", fill="navy", font=font)
        grid.paste(g_pil.crop((0, 0, min(g_pil.width, grid_w - 20), 64)), (10, y + 98))
    grid.save(out_dir / "phase3_baseline_grid.png")

    # Check C: 6 GB VRAM 5-Step LoRA Fine-Tuning Smoke Test
    logger.info("Starting 5-step PEFT LoRA 6 GB VRAM smoke test...")
    model.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # Cast T5 backbone to bfloat16 before LoRA wrapping to stay well below 6 GB VRAM
    model.T5 = model.T5.to(dtype=torch.bfloat16)
    lora_cfg = LoraConfig(
        r=scfg["lora_r"],
        lora_alpha=scfg["lora_alpha"],
        lora_dropout=scfg["lora_dropout"],
        target_modules=scfg["lora_target_modules"],
        bias="none",
    )
    model.T5 = get_peft_model(model.T5, lora_cfg)
    model.T5.enable_input_require_grads()
    model.T5.gradient_checkpointing_enable()
    model.T5.config.use_cache = False

    # Keep VAE frozen in fp32; unfreeze lightweight projection heads + sos
    model.set_training(model.vae, False)
    for mod in (model.vae_to_t5, model.t5_to_vae, model.sos):
        for p in mod.parameters():
            p.requires_grad_(True)
    model.padding_token.requires_grad_(False)
    model.padding_token_threshold.requires_grad_(False)

    model = model.to(device)
    model.T5.train()
    model.vae_to_t5.train()
    model.t5_to_vae.train()
    model.sos.train()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=scfg["lr"],
        weight_decay=0.01,
    )

    # Construct 5 real batches including worst-case long concatenated lines up to max_width_px
    sample_pairs = []
    for i in range(5):
        a = high_conf[i % len(high_conf)]
        b = high_conf[(i + 1) % len(high_conf)]
        canvas_pil = build_training_canvas(
            Image.open(a["image"]),
            Image.open(b["image"]),
            target_height=64,
            right_pad_px=96,
            max_width_px=scfg["max_width_px"],
        )
        txt = f"{a['text_ocr']} {b['text_ocr']}".strip()
        sample_pairs.append((canvas_pil, txt))

    step_logs = []
    optimizer.zero_grad(set_to_none=True)
    for step_idx, (c_pil, txt) in enumerate(sample_pairs, start=1):
        t_s0 = time.time()
        img_t = prepare_emuru_image(c_pil).unsqueeze(0).to(device)
        tok = model.tokenizer([txt], return_tensors="pt", padding=True, return_attention_mask=True)
        input_ids = tok.input_ids.to(device)
        attn_mask = tok.attention_mask.to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            loss, _, _ = model(
                img=img_t,
                input_ids=input_ids,
                attention_mask=attn_mask,
                noise=scfg["teacher_noise"],
            )
        loss.backward()
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=1.0
            ).item()
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        step_ms = (time.time() - t_s0) * 1000.0
        alloc_mib = round(torch.cuda.memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
        step_logs.append(
            {
                "step": step_idx,
                "canvas_width_px": c_pil.width,
                "loss_mse": round(float(loss.item()), 5),
                "grad_norm": round(grad_norm, 4),
                "finite_grad": bool(math.isfinite(grad_norm) and grad_norm > 0),
                "step_ms": round(step_ms, 1),
                "alloc_mib": alloc_mib,
            }
        )
        logger.info("Smoke step %d/5: %s", step_idx, step_logs[-1])

    peak_alloc_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
    peak_reserved_mib = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0

    report = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "vram_total_mib": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0,
        "checkpoint_load_info": load_info,
        "vae_reconstruction": vae_stats,
        "inference_peak_alloc_mib": inf_peak_mib,
        "inference_mean_sec_per_line": round(float(np.mean(inf_times)), 2),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": round(100.0 * trainable_params / total_params, 2),
        "smoke_test_steps_completed": len(step_logs),
        "peak_vram_allocated_mib": peak_alloc_mib,
        "peak_vram_reserved_mib": peak_reserved_mib,
        "fits_within_6gb_budget": bool(peak_reserved_mib < 5600.0),
        "all_gradients_finite": all(s["finite_grad"] for s in step_logs),
        "steps": step_logs,
    }
    report_path = out_dir / "vram_feasibility_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("VRAM feasibility report written to %s", report_path)


if __name__ == "__main__":
    main()
