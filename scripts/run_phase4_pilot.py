"""Run Step 7: Small-scale Phase 4 Emuru LoRA pilot and baseline comparison."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import configure_environment, load_config, set_seed, setup_logging

configure_environment(load_config())

from src.evaluation.evaluate_pilot import evaluate_baseline_vs_pilot
from src.training.train_emuru_lora import run_lora_pilot_training


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    set_seed(cfg["seed"])
    logger = setup_logging(cfg, "phase4_pilot")

    readiness_path = Path(cfg["paths"]["project_root"]) / "docs" / "PHASE4_DATASET_READINESS.md"
    if not readiness_path.exists():
        raise RuntimeError(f"Phase 4 readiness gate {readiness_path} does not exist yet!")

    splits_dir = Path(cfg["paths"]["processed_dir"]) / "splits"
    train_recs = [json.loads(l) for l in (splits_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_recs = [json.loads(l) for l in (splits_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    test_recs = [json.loads(l) for l in (splits_dir / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    exp_dir = Path(cfg["paths"]["project_root"]) / "models" / "experiments" / "emuru_pilot_v1"
    train_summary = run_lora_pilot_training(
        cfg=cfg,
        train_records=train_recs,
        val_records=val_recs,
        exp_dir=exp_dir,
        max_optimizer_steps=args.steps,
        grad_accum_steps=8,
        eval_every=30,
        lr=5e-5,
        max_width_px=1408,
        resume=args.resume,
    )
    logger.info("Pilot training finished: %s", train_summary)

    # Pick a clean medium-width validation/train reference for fair baseline vs pilot comparison
    style_cands = [r for r in val_recs if 320 <= r.get("width_h64", 0) <= 820] or val_recs or train_recs
    style_ref = style_cands[0]

    eval_out = Path(cfg["paths"]["outputs_dir"]) / "fine_tuned" / "emuru_pilot_v1"
    eval_metrics = evaluate_baseline_vs_pilot(
        cfg=cfg,
        test_records=test_recs,
        style_ref=style_ref,
        adapter_dir=Path(train_summary["best_adapter_dir"]),
        out_dir=eval_out,
    )
    logger.info("Pilot evaluation finished: %s", {k: v for k, v in eval_metrics.items() if k != "per_prompt"})

    report_path = Path(cfg["paths"]["project_root"]) / "docs" / "PHASE4_PILOT_REPORT.md"
    md = f"""# Phase 4 Small-Scale Emuru LoRA Pilot Report

## 1. Pilot Training Summary (`emuru_pilot_v1`)
- **Dataset:** `{len(train_recs)}` train / `{len(val_recs)}` val / `{len(test_recs)}` held-out test verified lines
- **Pretrained baseline preserved:** Loaded read-only from `E:\\project\\models\\hf_cache`
- **Optimizer steps:** `{train_summary['steps_completed']}` (`grad_accum=8`, `lr=5e-5`, cosine schedule)
- **Elapsed time:** `{train_summary['elapsed_seconds']} s`
- **Step 0 Val MSE:** `{train_summary['init_val_mse']}` -> **Best Val MSE:** `{train_summary['best_val_mse']}`
- **Peak VRAM allocated / reserved:** `{train_summary['peak_vram_allocated_mib']} MiB` / `{train_summary['peak_vram_reserved_mib']} MiB`

## 2. Objective Evaluation: Pretrained Baseline vs. Pilot LoRA (`{eval_metrics['num_eval_prompts']}` Prompts)
| Metric | Pretrained Baseline | Pilot LoRA (`best_adapter`) |
| :--- | ---: | ---: |
| **CER** (TrOCR-large, lower is better) | {eval_metrics['baseline_cer']:.4f} | {eval_metrics['pilot_cer']:.4f} |
| **WER** (TrOCR-large, lower is better) | {eval_metrics['baseline_wer']:.4f} | {eval_metrics['pilot_wer']:.4f} |
| **Visual Similarity** (ResNet-50 cosine vs. `{eval_metrics['num_real_test_refs']}` held-out real lines) | {eval_metrics['baseline_resnet50_cosine_sim']:.4f} | {eval_metrics['pilot_resnet50_cosine_sim']:.4f} |

> **Similarity Metric Limitation:** {eval_metrics['similarity_metric_limitation']}

## 3. Per-Prompt Comparison
| Tag | Target | Baseline OCR | Baseline CER | Pilot OCR | Pilot CER |
| :--- | :--- | :--- | ---: | :--- | ---: |
"""
    for row in eval_metrics["per_prompt"]:
        md += f"| `{row['tag']}` | {row['target']} | {row['baseline_ocr']} | {row['baseline_cer']:.3f} | {row['pilot_ocr']} | {row['pilot_cer']:.3f} |\n"

    md += f"\n## 4. Visual Comparison Sheet\n- Saved at `{eval_metrics['comparison_image']}`.\n"
    report_path.write_text(md, encoding="utf-8")
    logger.info("Pilot report written to %s", report_path)


if __name__ == "__main__":
    main()
