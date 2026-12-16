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

from src.models.emuru_wrapper import Emuru, build_training_canvas, prepare_emuru_image

logger = logging.getLogger("personalscript.train_emuru_lora")


def build_single_line_canvas(
    line_img: Image.Image,
    target_height: int = 64,
    right_pad_px: int = 96,
    max_width_px: int = 1408,
) -> Image.Image:
    """Create a single-line canvas [line | white right pad] for direct style/glyph MSE learning."""
    w = max(8, int(round(line_img.width * (target_height / float(line_img.height)))))
    w = min(w, max_width_px - right_pad_px)
    total_w = w + right_pad_px
    if total_w % 8 != 0:
        total_w = ((total_w // 8) + 1) * 8
    canvas = Image.new("RGB", (total_w, target_height), color=(255, 255, 255))
    canvas.paste(line_img.convert("RGB").resize((w, target_height), Image.Resampling.LANCZOS), (0, 0))
    return canvas


def build_paired_canvas(
    style_img: Image.Image,
    target_img: Image.Image,
    target_height: int = 64,
    space_px: int = 24,
    right_pad_px: int = 96,
    max_width_px: int = 1408,
) -> Tuple[Image.Image, bool]:
    """Create [style_line | space | target_line | right_pad]; returns (canvas, used_pair)."""
    s_w = max(8, int(round(style_img.width * (target_height / float(style_img.height)))))
    t_w = max(8, int(round(target_img.width * (target_height / float(target_img.height)))))
    total_w = s_w + space_px + t_w + right_pad_px
    if total_w > max_width_px:
        return build_single_line_canvas(target_img, target_height, right_pad_px, max_width_px), False
    if total_w % 8 != 0:
        total_w = ((total_w // 8) + 1) * 8
    canvas = Image.new("RGB", (total_w, target_height), color=(255, 255, 255))
    canvas.paste(style_img.convert("RGB").resize((s_w, target_height), Image.Resampling.LANCZOS), (0, 0))
    canvas.paste(target_img.convert("RGB").resize((t_w, target_height), Image.Resampling.LANCZOS), (s_w + space_px, 0))
    return canvas, True


def save_adapter_bundle(model: Emuru, save_dir: Path, step: int, val_loss: float) -> None:
    """Save PEFT LoRA weights and trainable Emuru adapter heads without touching pretrained cache."""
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
    """Attach saved PEFT LoRA + trainable heads onto a clean pretrained Emuru instance."""
    model.T5 = model.T5.to(dtype=torch.bfloat16)
    model.T5 = PeftModel.from_pretrained(model.T5, str(adapter_dir / "t5_lora"), is_trainable=False)
    heads = torch.load(adapter_dir / "emuru_heads.pt", map_location="cpu", weights_only=True)
    model.vae_to_t5.load_state_dict(heads["vae_to_t5"])
    model.t5_to_vae.load_state_dict(heads["t5_to_vae"])
    model.sos.load_state_dict(heads["sos"])
    model = model.to(device)
    model.eval()
    return model


@torch.no_grad()
def evaluate_val_mse(
    model: Emuru,
    val_records: List[Dict[str, Any]],
    device: str = "cuda",
    max_width_px: int = 1408,
) -> float:
    """Evaluate mean latent MSE loss on validation split (paired & single)."""
    was_training = model.T5.training
    model.T5.eval()
    model.vae_to_t5.eval()
    model.t5_to_vae.eval()
    model.sos.eval()

    losses: List[float] = []
    for i, rec in enumerate(val_records):
        im = Image.open(rec["image"])
        if len(val_records) >= 2:
            style_rec = val_records[(i - 1) % len(val_records)]
            s_im = Image.open(style_rec["image"])
            canvas, paired = build_paired_canvas(s_im, im, max_width_px=max_width_px)
            txt = f"{style_rec['text']} {rec['text']}" if paired else rec["text"]
        else:
            canvas = build_single_line_canvas(im, max_width_px=max_width_px)
            txt = rec["text"]

        img_t = prepare_emuru_image(canvas).unsqueeze(0).to(device)
        tok = model.tokenizer([txt], return_tensors="pt", padding=True, return_attention_mask=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            loss, _, _ = model(
                img=img_t,
                input_ids=tok.input_ids.to(device),
                attention_mask=tok.attention_mask.to(device),
                noise=0.0,
            )
        losses.append(float(loss.item()))

    if was_training:
        model.T5.train()
        model.vae_to_t5.train()
        model.t5_to_vae.train()
        model.sos.train()
    return float(sum(losses) / max(1, len(losses)))


@torch.no_grad()
def generate_preview_strip(
    model: Emuru,
    style_rec: Dict[str, Any],
    prompts: List[str],
    out_path: Path,
) -> None:
    """Generate visual preview strip during training without modifying weights."""
    from PIL import ImageDraw, ImageFont

    was_training = model.T5.training
    model.T5.eval()
    model.vae_to_t5.eval()
    model.t5_to_vae.eval()
    model.sos.eval()

    s_pil = Image.open(style_rec["image"])
    s_t = prepare_emuru_image(s_pil).to(model.device)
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

    w = max(900, max(g.width for _, g in panels) + 30)
    canvas = Image.new("RGB", (w, 28 + 90 * len(panels)), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((8, 6), f"Style ref: {style_rec['text']}", fill="gray", font=font)
    for i, (p, g) in enumerate(panels):
        y = 26 + i * 90
        draw.text((8, y), f"Prompt: {p}", fill="navy", font=font)
        canvas.paste(g.crop((0, 0, min(g.width, w - 16), 64)), (8, y + 16))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)

    if was_training:
        model.T5.train()
        model.vae_to_t5.train()
        model.t5_to_vae.train()
        model.sos.train()


def run_lora_pilot_training(
    cfg: Dict[str, Any],
    train_records: List[Dict[str, Any]],
    val_records: List[Dict[str, Any]],
    exp_dir: Path,
    max_optimizer_steps: int = 120,
    grad_accum_steps: int = 8,
    eval_every: int = 30,
    lr: float = 5e-5,
    max_width_px: int = 1408,
    resume: bool = False,
) -> Dict[str, Any]:
    """Run resumable LoRA + head fine-tuning pilot within 6 GB VRAM."""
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
            lora_alpha=scfg["lora_alpha"],
            lora_dropout=scfg["lora_dropout"],
            target_modules=scfg["lora_target_modules"],
            bias="none",
        )
        model.T5 = get_peft_model(model.T5, lora_cfg)

    model.T5.enable_input_require_grads()
    model.T5.gradient_checkpointing_enable()
    model.T5.config.use_cache = False
    model.set_training(model.vae, False)
    for mod in (model.vae_to_t5, model.t5_to_vae, model.sos):
        for p in mod.parameters():
            p.requires_grad_(True)
    model.padding_token.requires_grad_(False)
    model.padding_token_threshold.requires_grad_(False)

    model = model.to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * max_optimizer_steps)),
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

    preview_style = val_records[0] if val_records else train_records[0]
    preview_prompts = [
        "Machine learning requires verified data.",
        "Wait: is this 100% my handwriting?",
        "Sheet 4, Question 2: 0.4 x 0.5 = 0.20",
    ]

    # Step 0 baseline validation (keep best_val_loss=inf so best_adapter always reflects trained weights)
    init_val = evaluate_val_mse(model, val_records, device=device, max_width_px=max_width_px)
    logger.info("Step 0 validation MSE: %.5f", init_val)

    rng = random.Random(cfg["seed"])
    metrics_path = exp_dir / "metrics.jsonl"
    if not resume:
        metrics_path.write_text(json.dumps({"step": 0, "val_mse": round(init_val, 5)}) + "\n", encoding="utf-8")

    model.T5.train()
    model.vae_to_t5.train()
    model.t5_to_vae.train()
    model.sos.train()
    optimizer.zero_grad(set_to_none=True)

    t_start = time.time()
    for opt_step in range(start_step + 1, max_optimizer_steps + 1):
        t_s0 = time.time()
        accum_loss = 0.0
        for micro in range(grad_accum_steps):
            rec = rng.choice(train_records)
            im = Image.open(rec["image"])
            if rng.random() < 0.5 and len(train_records) >= 2:
                s_rec = rng.choice(train_records)
                if s_rec["id"] == rec["id"]:
                    s_rec = train_records[(train_records.index(rec) + 1) % len(train_records)]
                canvas, paired = build_paired_canvas(Image.open(s_rec["image"]), im, max_width_px=max_width_px)
                txt = f"{s_rec['text']} {rec['text']}" if paired else rec["text"]
            else:
                canvas = build_single_line_canvas(im, max_width_px=max_width_px)
                txt = rec["text"]

            img_t = prepare_emuru_image(canvas).unsqueeze(0).to(device)
            tok = model.tokenizer([txt], return_tensors="pt", padding=True, return_attention_mask=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                loss, _, _ = model(
                    img=img_t,
                    input_ids=tok.input_ids.to(device),
                    attention_mask=tok.attention_mask.to(device),
                    noise=scfg["teacher_noise"],
                )
            scaled = loss / float(grad_accum_steps)
            scaled.backward()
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
            logger.info("Step %d/%d | train_mse=%.5f | val_mse=%.5f | best=%.5f", opt_step, max_optimizer_steps, accum_loss, val_loss, best_val_loss)
        elif opt_step % 10 == 0:
            logger.info("Step %d/%d | train_mse=%.5f | grad_norm=%.3f", opt_step, max_optimizer_steps, accum_loss, grad_norm)

        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(row_log) + "\n")

    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
    peak_res = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
    summary = {
        "steps_completed": max_optimizer_steps,
        "elapsed_seconds": round(time.time() - t_start, 1),
        "init_val_mse": round(init_val, 5),
        "best_val_mse": round(best_val_loss, 5),
        "peak_vram_allocated_mib": peak_alloc,
        "peak_vram_reserved_mib": peak_res,
        "best_adapter_dir": str(exp_dir / "best_adapter"),
    }
    (exp_dir / "pilot_training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
