"""V4 Emuru LoRA trainer: cloud-ready (P100/T4/A100/RTX 3060), style-internalization curriculum, and GPU benchmarking."""

from __future__ import annotations

import json
import logging
import math
import random
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import jiwer
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image, ImageDraw, ImageFont
from transformers.optimization import get_cosine_schedule_with_warmup

from src.generation.line_generator import build_clean_style_pool
from src.handwriting_extraction.v4_cleaner import clean_and_whiten_line_v4
from src.models.emuru_wrapper import Emuru, prepare_emuru_image, tight_trim_line_image
from src.training.train_emuru_lora import (
    build_multi_target_canvas,
    build_paired_canvas,
    build_single_line_canvas,
    detect_generation_collapse,
    evaluate_val_mse,
    save_adapter_bundle,
)
from src.transcription.chunked_ocr import ChunkedLocalTrOCR

logger = logging.getLogger("personalscript.train_emuru_v4")


def detect_gpu_and_precision() -> Dict[str, Any]:
    """Select safest mixed/full precision dtype per GPU architecture (avoids T5 fp16 NaN on P100/T4)."""
    if not torch.cuda.is_available():
        return {"device": "cpu", "gpu_name": "CPU", "vram_total_mib": 0.0, "amp_enabled": False, "t5_dtype": torch.float32}
    name = torch.cuda.get_device_name(0)
    vram_mib = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 1)
    bf16_ok = bool(torch.cuda.is_bf16_supported())
    # T5-large produces NaN under fp16; use bf16 where hardware-supported (Ampere+) and fp32 on P100/T4
    if bf16_ok:
        return {"device": "cuda", "gpu_name": name, "vram_total_mib": vram_mib, "amp_enabled": True, "t5_dtype": torch.bfloat16}
    return {"device": "cuda", "gpu_name": name, "vram_total_mib": vram_mib, "amp_enabled": False, "t5_dtype": torch.float32}


def _weighted_sample(records: List[Dict[str, Any]], weights: List[float], rng: random.Random) -> Dict[str, Any]:
    return rng.choices(records, weights=weights, k=1)[0]


def _compute_curriculum_weights(records: List[Dict[str, Any]]) -> List[float]:
    """Upweight verified samples containing digits or punctuation cleanly without duplicating rows."""
    ws = []
    for r in records:
        t = r.get("text", "")
        has_d = any(c.isdigit() for c in t)
        has_p = any(c in "?!:;,\"" for c in t)
        is_long = len(t) >= 38
        w = 1.0
        if has_d:
            w += 0.8
        if has_p:
            w += 0.4
        if is_long:
            w += 0.3
        ws.append(w)
    return ws


def run_gpu_benchmark(
    cfg: Dict[str, Any],
    train_records: List[Dict[str, Any]],
    grad_accum_steps: int = 8,
    max_width_px: int = 1792,
) -> Dict[str, Any]:
    """Run a controlled timing/VRAM benchmark compatible with direct RTX 3060 comparison."""
    hw = detect_gpu_and_precision()
    device = hw["device"]
    mcfg = cfg["model"]

    t0 = time.perf_counter()
    model, _ = Emuru.from_hf_checkpoint(
        emuru_repo=mcfg["emuru_repo"],
        vae_repo=mcfg["vae_repo"],
        tokenizer_repo=mcfg["tokenizer_repo"],
        t5_base_config=mcfg["t5_base_config"],
    )
    model.T5 = model.T5.to(dtype=hw["t5_dtype"])
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=cfg["training_smoke_test"]["lora_target_modules"],
        bias="none",
    )
    model.T5 = get_peft_model(model.T5, lora_cfg)
    model.T5.enable_input_require_grads()
    model.T5.gradient_checkpointing_enable()
    model.T5.config.use_cache = False
    model.set_training(model.vae, False)
    for mod in (model.vae_to_t5, model.t5_to_vae, model.sos):
        model.set_training(mod, False)
    model.padding_token.requires_grad_(False)
    model.padding_token_threshold.requires_grad_(False)
    model = model.to(device)
    load_sec = round(time.perf_counter() - t0, 2)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=6e-6)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t_dl0 = time.perf_counter()
    trimmed_widths = {r["id"]: tight_trim_line_image(Image.open(r["image"])).width for r in train_records[:64]}
    dataload_sec = round(time.perf_counter() - t_dl0, 3)

    # Benchmark 2 optimizer steps (2 * grad_accum_steps micro-steps)
    rng = random.Random(42)
    sample_pool = train_records[:64]
    model.T5.train()
    opt.zero_grad(set_to_none=True)
    if device == "cuda":
        torch.cuda.synchronize()
    t_train0 = time.perf_counter()
    for _ in range(2):
        for _ in range(grad_accum_steps):
            rec = rng.choice(sample_pool)
            s_rec = rng.choice([x for x in sample_pool if x["id"] != rec["id"]] or sample_pool)
            canvas, paired, loss_start = build_paired_canvas(
                Image.open(s_rec["image"]),
                Image.open(rec["image"]),
                max_width_px=max_width_px,
            )
            txt = f"{s_rec['text']} {rec['text']}" if paired else rec["text"]
            img_t = prepare_emuru_image(canvas).unsqueeze(0).to(device)
            tok = model.tokenizer([txt], return_tensors="pt", padding=True, return_attention_mask=True)
            with torch.amp.autocast("cuda", dtype=hw["t5_dtype"], enabled=hw["amp_enabled"]):
                loss, _, _ = model.forward_masked(
                    img=img_t,
                    input_ids=tok.input_ids.to(device),
                    attention_mask=tok.attention_mask.to(device),
                    loss_start_token=loss_start,
                    noise=0.20,
                )
            (loss / float(grad_accum_steps)).backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed_train = max(1e-3, time.perf_counter() - t_train0)

    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if device == "cuda" else 0.0
    peak_res = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1) if device == "cuda" else 0.0
    del model, opt
    if device == "cuda":
        torch.cuda.empty_cache()

    return {
        "gpu_name": hw["gpu_name"],
        "vram_total_mib": hw["vram_total_mib"],
        "t5_dtype": str(hw["t5_dtype"]),
        "amp_enabled": hw["amp_enabled"],
        "model_load_sec": load_sec,
        "sample_64_dataload_sec": dataload_sec,
        "opt_steps_benchmarked": 2,
        "grad_accum_steps": grad_accum_steps,
        "sec_per_opt_step": round(elapsed_train / 2.0, 2),
        "opt_steps_per_sec": round(2.0 / elapsed_train, 4),
        "peak_vram_allocated_mib": peak_alloc,
        "peak_vram_reserved_mib": peak_res,
    }


def export_merged_inference_bundle(cfg: Dict[str, Any], adapter_dir: Path, out_dir: Path) -> Path:
    """Verify adapter reload and export a merged T5-only PEFT-free weights folder for fast inference."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mcfg = cfg["model"]
    base, _ = Emuru.from_hf_checkpoint(
        emuru_repo=mcfg["emuru_repo"],
        vae_repo=mcfg["vae_repo"],
        tokenizer_repo=mcfg["tokenizer_repo"],
        t5_base_config=mcfg["t5_base_config"],
    )
    peft_t5 = PeftModel.from_pretrained(base.T5.to(dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32), str(adapter_dir / "t5_lora"), is_trainable=False)
    merged_t5 = peft_t5.merge_and_unload()
    merged_t5.save_pretrained(str(out_dir / "t5_merged"))
    shutil.copy2(adapter_dir / "emuru_heads.pt", out_dir / "emuru_heads.pt")
    del base, peft_t5, merged_t5
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_dir


def run_emuru_v4_training(
    cfg: Dict[str, Any],
    train_records: List[Dict[str, Any]],
    val_records: List[Dict[str, Any]],
    exp_dir: Path,
    max_optimizer_steps: int = 350,
    grad_accum_steps: int = 8,
    eval_every: int = 50,
    lr: float = 6e-6,
    lora_r: int = 16,
    lora_alpha: int = 16,
    teacher_noise: float = 0.20,
    max_width_px: int = 1792,
    full_line_prob: float = 0.35,
    multi_target_prob: float = 0.20,
    eval_max_new_tokens: int = 232,
    resume: bool = True,
) -> Dict[str, Any]:
    """Train Emuru V4 with style-internalization curriculum, higher latent noise, and auto-resume."""
    exp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = exp_dir / "checkpoints"
    samples_dir = exp_dir / "samples"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    hw = detect_gpu_and_precision()
    device = hw["device"]
    mcfg = cfg["model"]
    scfg = cfg["training_smoke_test"]

    train_cfg = {
        "exp_dir": str(exp_dir),
        "gpu_name": hw["gpu_name"],
        "vram_total_mib": hw["vram_total_mib"],
        "t5_dtype": str(hw["t5_dtype"]),
        "amp_enabled": hw["amp_enabled"],
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": scfg["lora_dropout"],
        "lora_target_modules": scfg["lora_target_modules"],
        "frozen_components": ["vae", "T5_base_weights", "vae_to_t5", "t5_to_vae", "sos", "padding_token", "padding_token_threshold"],
        "max_optimizer_steps": max_optimizer_steps,
        "grad_accum_steps": grad_accum_steps,
        "eval_every": eval_every,
        "lr": lr,
        "teacher_noise": teacher_noise,
        "max_width_px": max_width_px,
        "full_line_prob": full_line_prob,
        "multi_target_prob": multi_target_prob,
        "curriculum_weighted_sampling": True,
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
    model.T5 = model.T5.to(dtype=hw["t5_dtype"])

    latest_ckpt = ckpt_dir / "latest"
    resuming = bool(resume and latest_ckpt.exists() and (latest_ckpt / "trainer_state.pt").exists())
    if resuming:
        logger.info("Resuming V4 training from %s", latest_ckpt)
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

    model.set_training(model.vae, False)
    for mod in (model.vae_to_t5, model.t5_to_vae, model.sos):
        model.set_training(mod, False)
    model.padding_token.requires_grad_(False)
    model.padding_token_threshold.requires_grad_(False)

    model = model.to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in trainable_params)

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.10 * max_optimizer_steps)),
        num_training_steps=max_optimizer_steps,
    )

    start_step = 0
    best_val_loss = float("inf")
    best_step = 0
    best_key = (1.0, float("inf"), float("inf"))
    if resuming:
        st = torch.load(latest_ckpt / "trainer_state.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        start_step = int(st["step"])
        best_val_loss = float(st["best_val_loss"])
        best_step = int(st.get("best_step", 0))
        best_key = tuple(st.get("best_key", best_key))

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    trimmed_widths = {r["id"]: tight_trim_line_image(Image.open(r["image"])).width for r in train_records}
    sample_weights = _compute_curriculum_weights(train_records)
    style_pool = build_clean_style_pool(val_records or train_records, max_pool=5)
    preview_style = style_pool[0]
    preview_prompts = [
        ("short", "Hello Omar, personal script test."),
        ("long", "Careful data preparation prevents noisy training targets."),
        ("numbers_1", "Page 18 has 250 lines and 12 sections."),
        ("numbers_2", "Student ID 22010962 scored 98 out of 100."),
        ("punct_1", "Wait: is this really written by hand? Yes!"),
        ("punct_2", "Abort: discard the uncommitted changes; rollback."),
    ]

    init_val = evaluate_val_mse(model, val_records, device=device, max_width_px=max_width_px)
    metrics_path = exp_dir / "metrics.jsonl"
    if not resuming:
        metrics_path.write_text(json.dumps({"step": 0, "val_mse": round(init_val, 5)}) + "\n", encoding="utf-8")

    def _run_preview(step_idx: int) -> Dict[str, Any]:
        was_tr = model.T5.training
        model.T5.eval()
        s_trim = tight_trim_line_image(Image.open(preview_style["image"]))
        s_clean, _ = clean_and_whiten_line_v4(np.asarray(s_trim.convert("L"), dtype=np.uint8)) if False else (None, None)
        import numpy as _np
        s_clean_g, _ = clean_and_whiten_line_v4(_np.asarray(s_trim.convert("L"), dtype=_np.uint8))
        s_t = prepare_emuru_image(Image.fromarray(s_clean_g).convert("RGB")).to(device)

        tmp_dir = samples_dir / f"step_{step_idx:03d}_lines"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        panels = []
        paths = []
        cstats = []
        for tag, ptxt in preview_prompts:
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=hw["t5_dtype"], enabled=hw["amp_enabled"]):
                gen = model.generate_line(
                    style_text=preview_style["text"],
                    gen_text=ptxt,
                    style_img=s_t,
                    max_new_tokens=eval_max_new_tokens,
                )
            gp = tmp_dir / f"{tag}.png"
            gen.save(gp)
            paths.append(str(gp))
            cst = detect_generation_collapse(gen, max_new_tokens=eval_max_new_tokens)
            panels.append((tag, ptxt, gen, cst))
            cstats.append(cst)

        ocr = ChunkedLocalTrOCR("microsoft/trocr-large-handwritten", device=device)
        ocr_out = ocr.transcribe_lines(paths, chunk_batch_size=6)
        ocr.unload()

        gts = [p for _, p in preview_prompts]
        hyps = [o["text"] if o["text"] else " " for o in ocr_out]
        cer = float(jiwer.cer(gts, hyps))
        num_cer = float(jiwer.cer(gts[2:4], hyps[2:4]))
        punct_cer = float(jiwer.cer(gts[4:6], hyps[4:6]))
        collapse_rate = sum(1 for c in cstats if c["is_collapsed"]) / len(cstats)

        w_c = max(1160, max(g.width for _, _, g, _ in panels) + 32)
        canvas = Image.new("RGB", (w_c, 96 + 98 * len(panels)), "white")
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default()
        draw.text(
            (8, 6),
            f"V4 Step {step_idx} | CER={cer:.3f} | NumCER={num_cer:.3f} | PunctCER={punct_cer:.3f} | Collapse={collapse_rate:.2f}",
            fill="black",
            font=font,
        )
        canvas.paste(Image.fromarray(s_clean_g).convert("RGB").crop((0, 0, min(s_trim.width, w_c - 16), 64)), (8, 22))
        for idx_p, ((tag, ptxt, g, cst), oo) in enumerate(zip(panels, ocr_out)):
            y = 94 + idx_p * 98
            flag = "COLLAPSE" if cst["is_collapsed"] else "OK"
            draw.text((8, y), f"[{tag}] {ptxt} -> OCR: {oo['text']} (w={g.width}, {flag})", fill="darkred" if cst["is_collapsed"] else "navy", font=font)
            canvas.paste(g.crop((0, 0, min(g.width, w_c - 16), 64)), (8, y + 18))
        canvas.save(samples_dir / f"step_{step_idx:03d}.png")
        if was_tr:
            model.T5.train()
        return {
            "preview_cer": round(cer, 4),
            "preview_numbers_cer": round(num_cer, 4),
            "preview_punct_cer": round(punct_cer, 4),
            "preview_collapse_rate": round(collapse_rate, 3),
        }

    rng = random.Random(cfg["seed"] + start_step)
    model.T5.train()
    optimizer.zero_grad(set_to_none=True)

    t_start = time.time()
    consec_collapse = 0
    stopped_early_reason = None
    last_step = start_step

    for opt_step in range(start_step + 1, max_optimizer_steps + 1):
        last_step = opt_step
        t_s0 = time.time()
        accum_loss = 0.0
        for _ in range(grad_accum_steps):
            rec = _weighted_sample(train_records, sample_weights, rng)
            t_w = trimmed_widths[rec["id"]]
            im = Image.open(rec["image"])
            r_pad = rng.randint(88, 160)

            p_mode = rng.random()
            if p_mode < full_line_prob:
                canvas = build_single_line_canvas(im, right_pad_px=r_pad, max_width_px=max_width_px)
                txt = rec["text"]
                loss_start = 0
            elif p_mode < (full_line_prob + multi_target_prob) and t_w <= 650:
                s_cands = [r for r in train_records if r["id"] != rec["id"] and trimmed_widths[r["id"]] <= 480]
                if s_cands:
                    s_rec = rng.choice(s_cands)
                    rem_b = max_width_px - trimmed_widths[s_rec["id"]] - 16 - t_w - 16 - r_pad
                    b_cands = [r for r in train_records if r["id"] not in (rec["id"], s_rec["id"]) and trimmed_widths[r["id"]] <= rem_b]
                    if b_cands:
                        b_rec = _weighted_sample(b_cands, [1.0] * len(b_cands), rng)
                        canvas, paired, loss_start = build_multi_target_canvas(
                            Image.open(s_rec["image"]), im, Image.open(b_rec["image"]), right_pad_px=r_pad, max_width_px=max_width_px
                        )
                        txt = f"{s_rec['text']} {rec['text']} {b_rec['text']}" if paired else rec["text"]
                    else:
                        canvas = build_single_line_canvas(im, right_pad_px=r_pad, max_width_px=max_width_px)
                        txt, loss_start = rec["text"], 0
                else:
                    canvas = build_single_line_canvas(im, right_pad_px=r_pad, max_width_px=max_width_px)
                    txt, loss_start = rec["text"], 0
            else:
                max_sw = max_width_px - t_w - 16 - r_pad
                compat = [r for r in train_records if r["id"] != rec["id"] and trimmed_widths[r["id"]] <= max_sw]
                if compat:
                    s_rec = rng.choice(compat)
                    canvas, paired, loss_start = build_paired_canvas(
                        Image.open(s_rec["image"]), im, right_pad_px=r_pad, max_width_px=max_width_px
                    )
                    txt = f"{s_rec['text']} {rec['text']}" if paired else rec["text"]
                else:
                    canvas = build_single_line_canvas(im, right_pad_px=r_pad, max_width_px=max_width_px)
                    txt, loss_start = rec["text"], 0

            img_t = prepare_emuru_image(canvas).unsqueeze(0).to(device)
            tok = model.tokenizer([txt], return_tensors="pt", padding=True, return_attention_mask=True)
            with torch.amp.autocast("cuda", dtype=hw["t5_dtype"], enabled=hw["amp_enabled"]):
                loss, _, _ = model.forward_masked(
                    img=img_t,
                    input_ids=tok.input_ids.to(device),
                    attention_mask=tok.attention_mask.to(device),
                    loss_start_token=loss_start,
                    noise=teacher_noise,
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
            prev = _run_preview(opt_step)
            row_log["val_mse"] = round(val_loss, 5)
            row_log.update(prev)

            step_ckpt = ckpt_dir / f"step_{opt_step:03d}"
            save_adapter_bundle(model, step_ckpt, opt_step, val_loss)
            save_adapter_bundle(model, latest_ckpt, opt_step, val_loss)

            # Best checkpoint criterion balances zero collapse, preview CER, and validation MSE
            cand_key = (prev["preview_collapse_rate"], round(prev["preview_cer"], 3), round(val_loss, 4))
            if cand_key < best_key:
                best_key = cand_key
                best_val_loss = min(best_val_loss, val_loss)
                best_step = opt_step
                bdir = exp_dir / "best_adapter"
                if bdir.exists():
                    shutil.rmtree(bdir)
                shutil.copytree(step_ckpt, bdir)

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
                "Step %d/%d | train=%.5f | val=%.5f | cer=%.3f (num=%.3f, punct=%.3f) | col=%.2f | best=%d",
                opt_step,
                max_optimizer_steps,
                accum_loss,
                val_loss,
                prev["preview_cer"],
                prev["preview_numbers_cer"],
                prev["preview_punct_cer"],
                prev["preview_collapse_rate"],
                best_step,
            )

            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(row_log) + "\n")

            if prev["preview_collapse_rate"] >= 0.50:
                consec_collapse += 1
            else:
                consec_collapse = 0
            if consec_collapse >= 2:
                stopped_early_reason = f"collapse_rate >= 0.50 for 2 consecutive evals at step {opt_step}"
                break
        else:
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(row_log) + "\n")

    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if device == "cuda" else 0.0
    peak_res = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1) if device == "cuda" else 0.0
    summary = {
        "steps_completed": last_step,
        "stopped_early_reason": stopped_early_reason,
        "elapsed_seconds": round(time.time() - t_start, 1),
        "trainable_params": trainable_count,
        "total_params": total_params,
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
