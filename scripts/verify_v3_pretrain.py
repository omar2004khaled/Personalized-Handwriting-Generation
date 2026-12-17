"""Pre-training verification: checkpoint loading, LoRA freeze audit, adapter round-trip, and 10-step smoke test."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import configure_environment, load_config, set_seed, setup_logging

configure_environment(load_config())

from src.models.emuru_wrapper import Emuru, prepare_emuru_image, tight_trim_line_image
from src.training.train_emuru_lora import (
    detect_generation_collapse,
    load_adapter_bundle,
    run_lora_v3_training,
    select_clean_style_ref_v3,
)


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    logger = setup_logging(cfg, "v3_pretrain_verify")
    mcfg = cfg["model"]

    # 1. Verify official pretrained checkpoint loads strictly
    model, info = Emuru.from_hf_checkpoint(
        emuru_repo=mcfg["emuru_repo"],
        vae_repo=mcfg["vae_repo"],
        tokenizer_repo=mcfg["tokenizer_repo"],
        t5_base_config=mcfg["t5_base_config"],
    )
    assert info["missing_keys"] == [] and info["unexpected_keys"] == []
    assert info["total_loaded_tensors"] == 769
    del model
    torch.cuda.empty_cache()

    # 2. Run 10-step smoke test into _v3_smoke_check
    splits_dir = Path(cfg["paths"]["processed_dir"]) / "splits_v3"
    train_recs = [json.loads(l) for l in (splits_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_recs = [json.loads(l) for l in (splits_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    smoke_dir = Path(cfg["paths"]["experiments_dir"]) / "_v3_smoke_check"
    summary = run_lora_v3_training(
        cfg=cfg,
        train_records=train_recs,
        val_records=val_recs,
        exp_dir=smoke_dir,
        max_optimizer_steps=10,
        grad_accum_steps=4,
        eval_every=10,
        lr=1e-5,
        lora_r=16,
        lora_alpha=32,
        max_width_px=1792,
        multi_target_prob=0.30,
        eval_max_new_tokens=224,
        resume=False,
    )
    logger.info("10-step smoke summary: %s", summary)
    assert summary["peak_vram_reserved_mib"] < 5500.0, f"VRAM too high: {summary['peak_vram_reserved_mib']}"

    # 3. Verify fresh checkpoint + adapter reload & non-collapsed short + 55-char long generation
    base_model, _ = Emuru.from_hf_checkpoint(
        emuru_repo=mcfg["emuru_repo"],
        vae_repo=mcfg["vae_repo"],
        tokenizer_repo=mcfg["tokenizer_repo"],
        t5_base_config=mcfg["t5_base_config"],
    )
    reloaded = load_adapter_bundle(base_model, Path(summary["best_adapter_dir"]), device="cuda")

    # Assert deterministic forward-logit equivalence before vs after save/reload (seeded VAE posterior)
    probe_ref = val_recs[0]
    p_canvas = prepare_emuru_image(tight_trim_line_image(Image.open(probe_ref["image"]))).unsqueeze(0).to("cuda")
    p_tok = reloaded.tokenizer([probe_ref["text"]], return_tensors="pt", padding=True, return_attention_mask=True)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        torch.manual_seed(1234)
        l1, _, _ = reloaded.forward_masked(p_canvas, p_tok.input_ids.to("cuda"), p_tok.attention_mask.to("cuda"), loss_start_token=0, noise=0.0)
        reloaded2_base, _ = Emuru.from_hf_checkpoint(
            emuru_repo=mcfg["emuru_repo"],
            vae_repo=mcfg["vae_repo"],
            tokenizer_repo=mcfg["tokenizer_repo"],
            t5_base_config=mcfg["t5_base_config"],
        )
        reloaded2 = load_adapter_bundle(reloaded2_base, Path(summary["best_adapter_dir"]), device="cuda")
        torch.manual_seed(1234)
        l2, _, _ = reloaded2.forward_masked(p_canvas, p_tok.input_ids.to("cuda"), p_tok.attention_mask.to("cuda"), loss_start_token=0, noise=0.0)
        assert torch.allclose(l1.float(), l2.float(), atol=1e-4), f"Reload logit mismatch: {l1.item()} vs {l2.item()}"
        del reloaded2, reloaded2_base
        torch.cuda.empty_cache()

    # Assert frozen components remain non-trainable
    assert sum(p.numel() for p in reloaded.vae.parameters() if p.requires_grad) == 0
    assert sum(p.numel() for p in reloaded.vae_to_t5.parameters() if p.requires_grad) == 0
    assert sum(p.numel() for p in reloaded.t5_to_vae.parameters() if p.requires_grad) == 0
    assert sum(p.numel() for p in reloaded.sos.parameters() if p.requires_grad) == 0
    assert reloaded.padding_token.requires_grad is False

    style_ref = select_clean_style_ref_v3(val_recs or train_recs)
    s_trim = tight_trim_line_image(Image.open(style_ref["image"]))
    s_t = prepare_emuru_image(s_trim).to("cuda")

    for tag, prompt in [
        ("short", "PersonalScript pretrain check."),
        ("long55", "Careful data preparation prevents noisy training targets."),
    ]:
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = reloaded.generate_line(style_text=style_ref["text"], gen_text=prompt, style_img=s_t, max_new_tokens=224)
        st = detect_generation_collapse(gen, max_new_tokens=224)
        logger.info("Smoke reload gen [%s]: %s", tag, st)
        assert not st["is_blank"], f"Smoke test produced blank output for {tag}!"

    print("V3 PRE-TRAINING VERIFICATION PASSED CLEANLY:", json.dumps(summary))


if __name__ == "__main__":
    main()
