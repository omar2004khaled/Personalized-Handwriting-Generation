"""Resumable 6 GB VRAM Emuru LoRA fine-tuning trainer."""

from __future__ import annotations

import json
import logging
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image
from transformers.optimization import get_cosine_schedule_with_warmup

from src.models.emuru_wrapper import Emuru, prepare_emuru_image, tight_trim_line_image

logger = logging.getLogger("personalscript.train_emuru_lora")


def build_single_line_canvas(
    line_img: Image.Image,
    target_height: int = 64,
    right_pad_px: int = 88,
    max_width_px: int = 1664,
) -> Image.Image:
    """Create a tight-trimmed single-line canvas [line | white right pad]."""
    trimmed = tight_trim_line_image(line_img)
    w = max(8, int(round(trimmed.width * (target_height / float(trimmed.height)))))
    w = min(w, max_width_px - right_pad_px)
    total_w = w + right_pad_px
    if total_w % 8 != 0:
        total_w = ((total_w // 8) + 1) * 8
    canvas = Image.new("RGB", (total_w, target_height), color=(255, 255, 255))
    canvas.paste(trimmed.resize((w, target_height), Image.Resampling.LANCZOS), (0, 0))
    return canvas


def build_paired_canvas(
    style_img: Image.Image,
    target_img: Image.Image,
    target_height: int = 64,
    space_px: int = 16,
    right_pad_px: int = 88,
    max_width_px: int = 1664,
) -> Tuple[Image.Image, bool, int]:
    """Create tight-trimmed [style_line | space | target_line | right_pad]; returns (canvas, paired, loss_start_tok)."""
    s_trim = tight_trim_line_image(style_img)
    t_trim = tight_trim_line_image(target_img)
    s_w = max(8, int(round(s_trim.width * (target_height / float(s_trim.height)))))
    t_w = max(8, int(round(t_trim.width * (target_height / float(t_trim.height)))))
    total_w = s_w + space_px + t_w + right_pad_px
    if total_w > max_width_px:
        return build_single_line_canvas(t_trim, target_height, right_pad_px, max_width_px), False, 0
    if total_w % 8 != 0:
        total_w = ((total_w // 8) + 1) * 8
    canvas = Image.new("RGB", (total_w, target_height), color=(255, 255, 255))
    canvas.paste(s_trim.resize((s_w, target_height), Image.Resampling.LANCZOS), (0, 0))
    canvas.paste(t_trim.resize((t_w, target_height), Image.Resampling.LANCZOS), (s_w + space_px, 0))
    loss_start_tok = max(0, int(s_w // 8))
    return canvas, True, loss_start_tok


def build_multi_target_canvas(
    style_img: Image.Image,
    target_a: Image.Image,
    target_b: Image.Image,
    target_height: int = 64,
    space_px: int = 16,
    right_pad_px: int = 88,
    max_width_px: int = 1792,
) -> Tuple[Image.Image, bool, int]:
    """Concatenate [style | space | target_a | space | target_b | right_pad] for long-line supervision."""
    s_trim = tight_trim_line_image(style_img)
    a_trim = tight_trim_line_image(target_a)
    b_trim = tight_trim_line_image(target_b)
    s_w = max(8, int(round(s_trim.width * (target_height / float(s_trim.height)))))
    a_w = max(8, int(round(a_trim.width * (target_height / float(a_trim.height)))))
    b_w = max(8, int(round(b_trim.width * (target_height / float(b_trim.height)))))

    total_w = s_w + space_px + a_w + space_px + b_w + right_pad_px
    if s_w > 460 or total_w > max_width_px:
        return build_paired_canvas(
            style_img=s_trim,
            target_img=a_trim,
            target_height=target_height,
            space_px=space_px,
            right_pad_px=right_pad_px,
            max_width_px=max_width_px,
        )
    if total_w % 8 != 0:
        total_w = ((total_w // 8) + 1) * 8

    canvas = Image.new("RGB", (total_w, target_height), color=(255, 255, 255))
    canvas.paste(s_trim.resize((s_w, target_height), Image.Resampling.LANCZOS), (0, 0))
    canvas.paste(a_trim.resize((a_w, target_height), Image.Resampling.LANCZOS), (s_w + space_px, 0))
    canvas.paste(b_trim.resize((b_w, target_height), Image.Resampling.LANCZOS), (s_w + space_px + a_w + space_px, 0))
    loss_start_tok = max(0, int(s_w // 8))
    return canvas, True, loss_start_tok


def select_clean_style_ref_v3(
    records: List[Dict[str, Any]],
    min_w: int = 240,
    max_w: int = 780,
) -> Dict[str, Any]:
    """Pick a compact, crisp, unboxed prose line with clean white background for style conditioning."""
    import re
    import numpy as np

    bad_chars = set("[]\"'=<>+*/\\{}()-:")
    cands = []
    for r in records:
        txt = r.get("text", "").strip()
        if not (14 <= len(txt) <= 36) or "unstable" in txt.lower():
            continue
        if any(ch in bad_chars for ch in txt):
            continue
        if re.search(r"\d", txt):
            continue
        trim_im = tight_trim_line_image(Image.open(r["image"]))
        trim_w = trim_im.width
        if min_w <= trim_w <= max_w:
            alpha_frac = sum(c.isalpha() or c == " " for c in txt) / max(1, len(txt))
            if alpha_frac >= 0.92:
                g = np.asarray(trim_im.convert("L"), dtype=np.uint8)
                clean_bg = float((g > 235).mean())
                # Prefer clean background whiteness, high OCR confidence, and compact width <= 660
                score = r.get("ocr_confidence", 0.0) + 1.2 * clean_bg - 0.0005 * abs(trim_w - 580)
                cands.append((score, r))
    if cands:
        cands.sort(key=lambda x: x[0], reverse=True)
        return cands[0][1]
    return select_clean_style_ref(records, min_w=min_w, max_w=max(max_w, 780))


def detect_generation_collapse(pil_img: Image.Image, max_new_tokens: int = 224) -> Dict[str, Any]:
    """Detect blank collapse, runaway length, or periodic vertical corduroy stripe collapse."""
    import numpy as np

    gray = np.asarray(pil_img.convert("L"), dtype=np.uint8)
    dark = (gray < 190).astype(np.float32)
    ink_ratio = float(dark.mean())
    is_blank = (pil_img.width <= 24) or (ink_ratio < 0.005)
    is_runaway = pil_img.width >= (max_new_tokens * 8 - 8)

    max_autocorr = 0.0
    is_stripe = False
    if not is_blank and pil_img.width >= 520:
        right = dark[:, pil_img.width // 2 :]
        col_prof = right.mean(axis=0)
        centered = col_prof - col_prof.mean()
        denom = float(np.dot(centered, centered))
        if denom > 1e-6 and len(centered) > 48:
            corrs = []
            for lag in range(6, min(26, len(centered) // 2)):
                c = float(np.dot(centered[:-lag], centered[lag:]) / denom)
                corrs.append(c)
            if corrs:
                max_autocorr = max(corrs)
        # Corduroy stripes repeat every ~8-16 px and frequently run to max_new_tokens
        if (is_runaway and max_autocorr >= 0.42) or (max_autocorr >= 0.60):
            is_stripe = True

    is_collapsed = bool(is_blank or is_stripe)
    return {
        "width_px": int(pil_img.width),
        "ink_ratio": round(ink_ratio, 4),
        "is_blank": bool(is_blank),
        "is_runaway": bool(is_runaway),
        "max_lag_autocorr": round(max_autocorr, 4),
        "is_stripe_collapse": bool(is_stripe),
        "is_collapsed": is_collapsed,
        "completed_naturally": bool((not is_blank) and (not is_runaway)),
    }


def select_clean_style_ref(records: List[Dict[str, Any]], min_w: int = 340, max_w: int = 760) -> Dict[str, Any]:
    """Pick a crisp, unboxed validation/train line with tight trimmed ink width."""
    cands = []
    for r in records:
        if "[" in r.get("text", "") or "unstable" in r.get("text", "").lower():
            continue
        trim_w = tight_trim_line_image(Image.open(r["image"])).width
        if min_w <= trim_w <= max_w and len(r.get("text", "")) >= 14:
            cands.append((r.get("ocr_confidence", 0.0), r))
    if cands:
        cands.sort(key=lambda x: x[0], reverse=True)
        return cands[0][1]
    return records[0]


def save_adapter_bundle(model: Emuru, save_dir: Path, step: int, val_loss: float) -> None:
    """Save PEFT LoRA weights and Emuru heads without touching pretrained cache."""
    save_dir.mkdir(parents=True, exist_ok=True)
    model.T5.save_pretrained(str(save_dir / "t5_lora"))
    heads = {
        "vae_to_t5": model.vae_to_t5.state_dict(),
        "t5_to_vae": model.t5_to_vae.state_dict(),
        "sos": model.sos.state_dict(),
        "step": step,
        "val_loss": val_loss,
    }
    torch.save(heads, save_dir / "emuru_heads.pt")


def load_adapter_bundle(model: Emuru, adapter_dir: Path, device: str = "cuda") -> Emuru:
    """Attach saved PEFT LoRA + heads onto a clean pretrained Emuru instance."""
    model.T5 = model.T5.to(dtype=torch.bfloat16)
    model.T5 = PeftModel.from_pretrained(model.T5, str(adapter_dir / "t5_lora"), is_trainable=False)
    heads = torch.load(adapter_dir / "emuru_heads.pt", map_location="cpu", weights_only=True)
    model.vae_to_t5.load_state_dict(heads["vae_to_t5"])
    model.t5_to_vae.load_state_dict(heads["t5_to_vae"])
    model.sos.load_state_dict(heads["sos"])
    model = model.to(device)
    model.set_training(model, False)
    return model


@torch.no_grad()
def evaluate_val_mse(
    model: Emuru,
    val_records: List[Dict[str, Any]],
    device: str = "cuda",
    max_width_px: int = 1664,
) -> float:
    """Evaluate mean continuation latent MSE loss on validation split."""
    was_training = model.T5.training
    model.T5.eval()

    losses: List[float] = []
    for i, rec in enumerate(val_records):
        im = Image.open(rec["image"])
        if len(val_records) >= 2:
            style_rec = val_records[(i - 1) % len(val_records)]
            s_im = Image.open(style_rec["image"])
            canvas, paired, loss_start = build_paired_canvas(s_im, im, max_width_px=max_width_px)
            txt = f"{style_rec['text']} {rec['text']}" if paired else rec["text"]
        else:
            canvas = build_single_line_canvas(im, max_width_px=max_width_px)
            txt = rec["text"]
            loss_start = 0

        img_t = prepare_emuru_image(canvas).unsqueeze(0).to(device)
        tok = model.tokenizer([txt], return_tensors="pt", padding=True, return_attention_mask=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            loss, _, _ = model.forward_masked(
                img=img_t,
                input_ids=tok.input_ids.to(device),
                attention_mask=tok.attention_mask.to(device),
                loss_start_token=loss_start,
                noise=0.0,
            )
        losses.append(float(loss.item()))

    if was_training:
        model.T5.train()
    return float(sum(losses) / max(1, len(losses)))


@torch.no_grad()
def generate_preview_strip(
    model: Emuru,
    style_rec: Dict[str, Any],
    prompts: List[str],
    out_path: Path,
) -> None:
    """Generate visual preview strip during training using tight-trimmed style image."""
    from PIL import ImageDraw, ImageFont

    was_training = model.T5.training
    model.T5.eval()

    s_trim = tight_trim_line_image(Image.open(style_rec["image"]))
    s_t = prepare_emuru_image(s_trim).to(model.device)
    panels = []
    for p in prompts:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(str(model.device).startswith("cuda"))):
            gen = model.generate_line(
                style_text=style_rec["text"],
                gen_text=p,
                style_img=s_t,
                max_new_tokens=160,
            )
        panels.append((p, gen))

    w = max(950, max(g.width for _, g in panels) + 30)
    canvas = Image.new("RGB", (w, 94 + 90 * len(panels)), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((8, 6), f"Style ref: {style_rec['text']} (trimmed w={s_trim.width})", fill="gray", font=font)
    canvas.paste(s_trim.crop((0, 0, min(s_trim.width, w - 16), 64)), (8, 22))
    for i, (p, g) in enumerate(panels):
        y = 92 + i * 90
        draw.text((8, y), f"Prompt: {p}", fill="navy", font=font)
        canvas.paste(g.crop((0, 0, min(g.width, w - 16), 64)), (8, y + 16))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)

    if was_training:
        model.T5.train()


def run_lora_pilot_training(
    cfg: Dict[str, Any],
    train_records: List[Dict[str, Any]],
    val_records: List[Dict[str, Any]],
    exp_dir: Path,
    max_optimizer_steps: int = 100,
    grad_accum_steps: int = 8,
    eval_every: int = 25,
    lr: float = 2e-5,
    max_width_px: int = 1664,
    resume: bool = False,
) -> Dict[str, Any]:
    """Run resumable T5-only LoRA paired-continuation fine-tuning within 6 GB VRAM."""
    exp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = exp_dir / "checkpoints"
    samples_dir = exp_dir / "samples"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    mcfg = cfg["model"]
    scfg = cfg["training_smoke_test"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, _ = Emuru.from_hf_checkpoint(
        emuru_repo=mcfg["emuru_repo"],
        vae_repo=mcfg["vae_repo"],
        tokenizer_repo=mcfg["tokenizer_repo"],
        t5_base_config=mcfg["t5_base_config"],
    )
    model.T5 = model.T5.to(dtype=torch.bfloat16)

    latest_ckpt = ckpt_dir / "latest"
    if resume and latest_ckpt.exists():
        logger.info("Resuming LoRA pilot from %s", latest_ckpt)
        model.T5 = PeftModel.from_pretrained(model.T5, str(latest_ckpt / "t5_lora"), is_trainable=True)
        heads = torch.load(latest_ckpt / "emuru_heads.pt", map_location="cpu", weights_only=True)
        model.vae_to_t5.load_state_dict(heads["vae_to_t5"])
        model.t5_to_vae.load_state_dict(heads["t5_to_vae"])
        model.sos.load_state_dict(heads["sos"])
    else:
        lora_cfg = LoraConfig(
            r=scfg["lora_r"],
            lora_alpha=16,
            lora_dropout=scfg["lora_dropout"],
            target_modules=scfg["lora_target_modules"],
            bias="none",
        )
        model.T5 = get_peft_model(model.T5, lora_cfg)

    model.T5.enable_input_require_grads()
    model.T5.gradient_checkpointing_enable()
    model.T5.config.use_cache = False

    # Freeze VAE, projection heads, sos, and padding tokens so latent alignment never drifts
    model.set_training(model.vae, False)
    for mod in (model.vae_to_t5, model.t5_to_vae, model.sos):
        model.set_training(mod, False)
    model.padding_token.requires_grad_(False)
    model.padding_token_threshold.requires_grad_(False)

    model = model.to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.15 * max_optimizer_steps)),
        num_training_steps=max_optimizer_steps,
    )

    start_step = 0
    best_val_loss = float("inf")
    if resume and (latest_ckpt / "trainer_state.pt").exists():
        st = torch.load(latest_ckpt / "trainer_state.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        start_step = int(st["step"])
        best_val_loss = float(st["best_val_loss"])

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # Precompute tight trimmed widths so we always pick compatible style-target pairs
    trimmed_widths = {r["id"]: tight_trim_line_image(Image.open(r["image"])).width for r in train_records}

    preview_style = select_clean_style_ref(val_records or train_records)
    preview_prompts = [
        "Machine learning requires verified data.",
        "Wait: is this 100% my handwriting?",
        "Sheet 4, Question 2: 0.4 x 0.5 = 0.20",
    ]

    init_val = evaluate_val_mse(model, val_records, device=device, max_width_px=max_width_px)
    logger.info("Step 0 validation MSE (masked continuation): %.5f", init_val)

    rng = random.Random(cfg["seed"])
    metrics_path = exp_dir / "metrics.jsonl"
    if not resume:
        metrics_path.write_text(json.dumps({"step": 0, "val_mse": round(init_val, 5)}) + "\n", encoding="utf-8")

    model.T5.train()
    optimizer.zero_grad(set_to_none=True)

    paired_count = 0
    total_micro = 0
    t_start = time.time()

    for opt_step in range(start_step + 1, max_optimizer_steps + 1):
        t_s0 = time.time()
        accum_loss = 0.0
        for _ in range(grad_accum_steps):
            rec = rng.choice(train_records)
            t_w = trimmed_widths[rec["id"]]
            max_style_w = max_width_px - t_w - 16 - 88
            compat_styles = [r for r in train_records if r["id"] != rec["id"] and trimmed_widths[r["id"]] <= max_style_w]

            im = Image.open(rec["image"])
            if compat_styles:
                s_rec = rng.choice(compat_styles)
                canvas, paired, loss_start = build_paired_canvas(
                    Image.open(s_rec["image"]), im, max_width_px=max_width_px
                )
                txt = f"{s_rec['text']} {rec['text']}" if paired else rec["text"]
                if paired:
                    paired_count += 1
            else:
                canvas = build_single_line_canvas(im, max_width_px=max_width_px)
                txt = rec["text"]
                loss_start = 0
            total_micro += 1

            img_t = prepare_emuru_image(canvas).unsqueeze(0).to(device)
            tok = model.tokenizer([txt], return_tensors="pt", padding=True, return_attention_mask=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                loss, _, _ = model.forward_masked(
                    img=img_t,
                    input_ids=tok.input_ids.to(device),
                    attention_mask=tok.attention_mask.to(device),
                    loss_start_token=loss_start,
                    noise=scfg["teacher_noise"],
                )
            (loss / float(grad_accum_steps)).backward()
            accum_loss += float(loss.item()) / float(grad_accum_steps)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0).item())
        if not math.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite gradient norm at step {opt_step}: {grad_norm}")
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        row_log: Dict[str, Any] = {
            "step": opt_step,
            "train_mse": round(accum_loss, 5),
            "grad_norm": round(grad_norm, 4),
            "lr": round(float(scheduler.get_last_lr()[0]), 7),
            "step_sec": round(time.time() - t_s0, 2),
        }

        if opt_step % eval_every == 0 or opt_step == max_optimizer_steps:
            val_loss = evaluate_val_mse(model, val_records, device=device, max_width_px=max_width_px)
            row_log["val_mse"] = round(val_loss, 5)
            save_adapter_bundle(model, latest_ckpt, opt_step, val_loss)
            torch.save(
                {
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "step": opt_step,
                    "best_val_loss": min(best_val_loss, val_loss),
                },
                latest_ckpt / "trainer_state.pt",
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_adapter_bundle(model, exp_dir / "best_adapter", opt_step, val_loss)
            generate_preview_strip(model, preview_style, preview_prompts, samples_dir / f"step_{opt_step:03d}.png")
            logger.info(
                "Step %d/%d | train_mse=%.5f | val_mse=%.5f | best=%.5f | paired=%.1f%%",
                opt_step,
                max_optimizer_steps,
                accum_loss,
                val_loss,
                best_val_loss,
                100.0 * paired_count / max(1, total_micro),
            )
        elif opt_step % 10 == 0:
            logger.info("Step %d/%d | train_mse=%.5f | grad_norm=%.3f", opt_step, max_optimizer_steps, accum_loss, grad_norm)

        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(row_log) + "\n")

    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
    peak_res = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
    summary = {
        "steps_completed": max_optimizer_steps,
        "elapsed_seconds": round(time.time() - t_start, 1),
        "paired_ratio": round(paired_count / max(1, total_micro), 4),
        "init_val_mse": round(init_val, 5),
        "best_val_mse": round(best_val_loss, 5),
        "peak_vram_allocated_mib": peak_alloc,
        "peak_vram_reserved_mib": peak_res,
        "best_adapter_dir": str(exp_dir / "best_adapter"),
    }
    (exp_dir / "pilot_training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_lora_v3_training(
    cfg: Dict[str, Any],
    train_records: List[Dict[str, Any]],
    val_records: List[Dict[str, Any]],
    exp_dir: Path,
    max_optimizer_steps: int = 500,
    grad_accum_steps: int = 8,
    eval_every: int = 50,
    lr: float = 1e-5,
    lora_r: int = 16,
    lora_alpha: int = 32,
    max_width_px: int = 1792,
    multi_target_prob: float = 0.30,
    eval_max_new_tokens: int = 224,
    resume: bool = False,
) -> Dict[str, Any]:
    """Run v3 T5-only LoRA fine-tuning with long multi-target canvases, OCR preview checks, and early stopping."""
    import shutil
    import jiwer
    from PIL import ImageDraw, ImageFont
    from src.transcription.chunked_ocr import ChunkedLocalTrOCR

    exp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = exp_dir / "checkpoints"
    samples_dir = exp_dir / "samples"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    mcfg = cfg["model"]
    scfg = cfg["training_smoke_test"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_cfg = {
        "exp_dir": str(exp_dir),
        "emuru_repo": mcfg["emuru_repo"],
        "vae_repo": mcfg["vae_repo"],
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": scfg["lora_dropout"],
        "lora_target_modules": scfg["lora_target_modules"],
        "frozen_components": ["vae", "T5_base_weights", "vae_to_t5", "t5_to_vae", "sos", "padding_token", "padding_token_threshold"],
        "max_optimizer_steps": max_optimizer_steps,
        "grad_accum_steps": grad_accum_steps,
        "eval_every": eval_every,
        "lr": lr,
        "warmup_steps": max(1, min(50, int(0.10 * max_optimizer_steps))),
        "max_width_px": max_width_px,
        "multi_target_prob": multi_target_prob,
        "teacher_noise": scfg["teacher_noise"],
        "eval_max_new_tokens": eval_max_new_tokens,
        "num_train_records": len(train_records),
        "num_val_records": len(val_records),
        "seed": cfg["seed"],
    }
    (exp_dir / "train_config.json").write_text(json.dumps(train_cfg, indent=2), encoding="utf-8")

    model, _ = Emuru.from_hf_checkpoint(
        emuru_repo=mcfg["emuru_repo"],
        vae_repo=mcfg["vae_repo"],
        tokenizer_repo=mcfg["tokenizer_repo"],
        t5_base_config=mcfg["t5_base_config"],
    )
    model.T5 = model.T5.to(dtype=torch.bfloat16)

    latest_ckpt = ckpt_dir / "latest"
    if resume and latest_ckpt.exists():
        logger.info("Resuming v3 LoRA from %s", latest_ckpt)
        model.T5 = PeftModel.from_pretrained(model.T5, str(latest_ckpt / "t5_lora"), is_trainable=True)
        heads = torch.load(latest_ckpt / "emuru_heads.pt", map_location="cpu", weights_only=True)
        model.vae_to_t5.load_state_dict(heads["vae_to_t5"])
        model.t5_to_vae.load_state_dict(heads["t5_to_vae"])
        model.sos.load_state_dict(heads["sos"])
    else:
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=scfg["lora_dropout"],
            target_modules=scfg["lora_target_modules"],
            bias="none",
        )
        model.T5 = get_peft_model(model.T5, lora_cfg)

    model.T5.enable_input_require_grads()
    model.T5.gradient_checkpointing_enable()
    model.T5.config.use_cache = False

    # Strictly freeze VAE, projection heads, sos, and padding tokens
    model.set_training(model.vae, False)
    for mod in (model.vae_to_t5, model.t5_to_vae, model.sos):
        model.set_training(mod, False)
    model.padding_token.requires_grad_(False)
    model.padding_token_threshold.requires_grad_(False)

    model = model.to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in trainable_params)
    logger.info("Trainable params: %d / %d (%.3f%%)", trainable_count, total_params, 100.0 * trainable_count / max(1, total_params))

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=train_cfg["warmup_steps"],
        num_training_steps=max_optimizer_steps,
    )

    start_step = 0
    best_val_loss = float("inf")
    best_step = 0
    best_key = (1.0, float("inf"), float("inf"))  # (collapse_rate, val_mse, preview_cer)
    if resume and (latest_ckpt / "trainer_state.pt").exists():
        st = torch.load(latest_ckpt / "trainer_state.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        start_step = int(st["step"])
        best_val_loss = float(st["best_val_loss"])
        best_step = int(st.get("best_step", 0))
        best_key = tuple(st.get("best_key", best_key))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    trimmed_widths = {r["id"]: tight_trim_line_image(Image.open(r["image"])).width for r in train_records}
    preview_style = select_clean_style_ref_v3(val_records or train_records)
    preview_prompts = [
        ("short", "Hello Omar, personal script test."),
        ("long", "Careful data preparation prevents noisy training targets."),
        ("numbers", "Sheet 4, Question 2: 0.4 x 0.5 = 0.20"),
        ("punct", "Wait: is this really written by hand? Yes!"),
    ]

    init_val = evaluate_val_mse(model, val_records, device=device, max_width_px=max_width_px)
    logger.info("Step 0 validation MSE: %.5f | Style ref: %s (%s)", init_val, preview_style["id"], preview_style["text"])

    metrics_path = exp_dir / "metrics.jsonl"
    if not resume:
        metrics_path.write_text(json.dumps({"step": 0, "val_mse": round(init_val, 5)}) + "\n", encoding="utf-8")

    def _run_preview_eval(step_idx: int) -> Dict[str, Any]:
        was_tr = model.T5.training
        model.T5.eval()
        s_trim = tight_trim_line_image(Image.open(preview_style["image"]))
        s_t = prepare_emuru_image(s_trim).to(device)
        tmp_dir = samples_dir / f"step_{step_idx:03d}_lines"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        panels = []
        img_paths = []
        col_stats = []
        for tag, prompt_txt in preview_prompts:
            with torch.inference_mode():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                    gen = model.generate_line(
                        style_text=preview_style["text"],
                        gen_text=prompt_txt,
                        style_img=s_t,
                        max_new_tokens=eval_max_new_tokens,
                    )
            gp = tmp_dir / f"{tag}.png"
            gen.save(gp)
            img_paths.append(str(gp))
            st_col = detect_generation_collapse(gen, max_new_tokens=eval_max_new_tokens)
            panels.append((tag, prompt_txt, gen, st_col))
            col_stats.append(st_col)

        ocr = ChunkedLocalTrOCR("microsoft/trocr-large-handwritten", device=device)
        ocr_out = ocr.transcribe_lines(img_paths, chunk_batch_size=4)
        ocr.unload()

        hyps = [o["text"] if o["text"] else " " for o in ocr_out]
        gts = [p for _, p in preview_prompts]
        cer = float(jiwer.cer(gts, hyps))
        collapse_rate = sum(1 for c in col_stats if c["is_collapsed"]) / max(1, len(col_stats))
        blank_rate = sum(1 for c in col_stats if c["is_blank"]) / max(1, len(col_stats))
        stripe_rate = sum(1 for c in col_stats if c["is_stripe_collapse"]) / max(1, len(col_stats))

        w_canvas = max(1100, max(g.width for _, _, g, _ in panels) + 32)
        canvas = Image.new("RGB", (w_canvas, 96 + 98 * len(panels)), "white")
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default()
        draw.text((8, 6), f"Step {step_idx} Preview | CER={cer:.3f} | Collapse={collapse_rate:.2f} | Style: {preview_style['text']}", fill="gray", font=font)
        canvas.paste(s_trim.crop((0, 0, min(s_trim.width, w_canvas - 16), 64)), (8, 22))
        for idx_p, ((tag, pt, g, cst), oo) in enumerate(zip(panels, ocr_out)):
            y = 94 + idx_p * 98
            flag = "COLLAPSE" if cst["is_collapsed"] else "OK"
            draw.text((8, y), f"[{tag}] {pt} -> OCR: {oo['text']} (w={g.width}, {flag})", fill="darkred" if cst["is_collapsed"] else "navy", font=font)
            canvas.paste(g.crop((0, 0, min(g.width, w_canvas - 16), 64)), (8, y + 18))
        canvas.save(samples_dir / f"step_{step_idx:03d}.png")

        if was_tr:
            model.T5.train()
        return {
            "preview_cer": round(cer, 4),
            "preview_collapse_rate": round(collapse_rate, 3),
            "preview_blank_rate": round(blank_rate, 3),
            "preview_stripe_rate": round(stripe_rate, 3),
        }

    rng = random.Random(cfg["seed"])
    model.T5.train()
    optimizer.zero_grad(set_to_none=True)

    paired_count = 0
    multi_count = 0
    total_micro = 0
    consec_collapse = 0
    consec_val_worse = 0
    prev_val_loss = init_val
    stopped_early_reason = None
    t_start = time.time()

    for opt_step in range(start_step + 1, max_optimizer_steps + 1):
        t_s0 = time.time()
        accum_loss = 0.0
        for _ in range(grad_accum_steps):
            rec = rng.choice(train_records)
            t_w = trimmed_widths[rec["id"]]
            im = Image.open(rec["image"])

            use_multi = (rng.random() < multi_target_prob) and (t_w <= 650)
            if use_multi:
                s_cands = [r for r in train_records if r["id"] != rec["id"] and trimmed_widths[r["id"]] <= 420]
                if s_cands:
                    s_rec = rng.choice(s_cands)
                    s_w = trimmed_widths[s_rec["id"]]
                    rem_b = max_width_px - s_w - 16 - t_w - 16 - 88
                    b_cands = [r for r in train_records if r["id"] not in (rec["id"], s_rec["id"]) and trimmed_widths[r["id"]] <= rem_b]
                    if b_cands:
                        b_rec = rng.choice(b_cands)
                        canvas, paired, loss_start = build_multi_target_canvas(
                            Image.open(s_rec["image"]),
                            im,
                            Image.open(b_rec["image"]),
                            max_width_px=max_width_px,
                        )
                        txt = f"{s_rec['text']} {rec['text']} {b_rec['text']}"
                        if paired:
                            paired_count += 1
                            multi_count += 1
                    else:
                        use_multi = False
                else:
                    use_multi = False

            if not use_multi:
                max_style_w = max_width_px - t_w - 16 - 88
                compat_styles = [r for r in train_records if r["id"] != rec["id"] and trimmed_widths[r["id"]] <= max_style_w]
                if compat_styles:
                    s_rec = rng.choice(compat_styles)
                    canvas, paired, loss_start = build_paired_canvas(
                        Image.open(s_rec["image"]), im, max_width_px=max_width_px
                    )
                    txt = f"{s_rec['text']} {rec['text']}" if paired else rec["text"]
                    if paired:
                        paired_count += 1
                else:
                    canvas = build_single_line_canvas(im, max_width_px=max_width_px)
                    txt = rec["text"]
                    loss_start = 0

            total_micro += 1
            img_t = prepare_emuru_image(canvas).unsqueeze(0).to(device)
            tok = model.tokenizer([txt], return_tensors="pt", padding=True, return_attention_mask=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                loss, _, _ = model.forward_masked(
                    img=img_t,
                    input_ids=tok.input_ids.to(device),
                    attention_mask=tok.attention_mask.to(device),
                    loss_start_token=loss_start,
                    noise=scfg["teacher_noise"],
                )
            (loss / float(grad_accum_steps)).backward()
            accum_loss += float(loss.item()) / float(grad_accum_steps)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0).item())
        if not math.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite gradient norm at step {opt_step}: {grad_norm}")
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        row_log: Dict[str, Any] = {
            "step": opt_step,
            "train_mse": round(accum_loss, 5),
            "grad_norm": round(grad_norm, 4),
            "lr": round(float(scheduler.get_last_lr()[0]), 7),
            "step_sec": round(time.time() - t_s0, 2),
        }

        if opt_step % eval_every == 0 or opt_step == max_optimizer_steps:
            val_loss = evaluate_val_mse(model, val_records, device=device, max_width_px=max_width_px)
            prev_metrics = _run_preview_eval(opt_step)
            row_log["val_mse"] = round(val_loss, 5)
            row_log.update(prev_metrics)

            step_ckpt = ckpt_dir / f"step_{opt_step:03d}"
            save_adapter_bundle(model, step_ckpt, opt_step, val_loss)
            save_adapter_bundle(model, latest_ckpt, opt_step, val_loss)

            cand_key = (prev_metrics["preview_collapse_rate"], val_loss, prev_metrics["preview_cer"])
            if cand_key < best_key:
                best_key = cand_key
                best_val_loss = min(best_val_loss, val_loss)
                best_step = opt_step
                best_dir = exp_dir / "best_adapter"
                if best_dir.exists():
                    shutil.rmtree(best_dir)
                shutil.copytree(step_ckpt, best_dir)
            elif val_loss < best_val_loss:
                best_val_loss = val_loss

            torch.save(
                {
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "step": opt_step,
                    "best_val_loss": best_val_loss,
                    "best_step": best_step,
                    "best_key": list(best_key),
                },
                latest_ckpt / "trainer_state.pt",
            )

            logger.info(
                "Step %d/%d | train=%.5f | val=%.5f | preview_cer=%.3f | collapse=%.2f | best_step=%d",
                opt_step,
                max_optimizer_steps,
                accum_loss,
                val_loss,
                prev_metrics["preview_cer"],
                prev_metrics["preview_collapse_rate"],
                best_step,
            )

            if prev_metrics["preview_collapse_rate"] >= 0.5:
                consec_collapse += 1
            else:
                consec_collapse = 0

            if opt_step >= 150 and val_loss > prev_val_loss + 1e-4:
                consec_val_worse += 1
            else:
                consec_val_worse = 0
            prev_val_loss = val_loss

            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(row_log) + "\n")

            if consec_collapse >= 2:
                stopped_early_reason = f"collapse_rate >= 0.5 for 2 consecutive evals at step {opt_step}"
                logger.warning("Early stop: %s", stopped_early_reason)
                break
            if consec_val_worse >= 3:
                stopped_early_reason = f"val_mse worsened for 3 consecutive evals after step 150 at step {opt_step}"
                logger.warning("Early stop: %s", stopped_early_reason)
                break
        else:
            if opt_step % 20 == 0:
                logger.info("Step %d/%d | train_mse=%.5f | grad_norm=%.3f", opt_step, max_optimizer_steps, accum_loss, grad_norm)
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(row_log) + "\n")

    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
    peak_res = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
    summary = {
        "steps_completed": opt_step if "opt_step" in locals() else start_step,
        "stopped_early_reason": stopped_early_reason,
        "elapsed_seconds": round(time.time() - t_start, 1),
        "trainable_params": trainable_count,
        "total_params": total_params,
        "paired_ratio": round(paired_count / max(1, total_micro), 4),
        "multi_target_ratio": round(multi_count / max(1, total_micro), 4),
        "init_val_mse": round(init_val, 5),
        "best_val_mse": round(best_val_loss, 5),
        "best_step": best_step,
        "best_selection_key": list(best_key),
        "peak_vram_allocated_mib": peak_alloc,
        "peak_vram_reserved_mib": peak_res,
        "best_adapter_dir": str(exp_dir / "best_adapter"),
    }
    (exp_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
