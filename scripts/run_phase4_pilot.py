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
from src.training.train_emuru_lora import run_lora_pilot_training, select_clean_style_ref


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", type=str, default="emuru_pilot_v2")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--eval_every", type=int, default=25)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    set_seed(cfg["seed"])
    logger = setup_logging(cfg, f"phase4_{args.exp_name}")

    readiness_path = Path(cfg["paths"]["project_root"]) / "docs" / "PHASE4_DATASET_READINESS.md"
    if not readiness_path.exists():
        raise RuntimeError(f"Phase 4 readiness gate {readiness_path} does not exist yet!")

    splits_dir = Path(cfg["paths"]["processed_dir"]) / "splits"
    train_recs = [json.loads(l) for l in (splits_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_recs = [json.loads(l) for l in (splits_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    test_recs = [json.loads(l) for l in (splits_dir / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    exp_dir = Path(cfg["paths"]["project_root"]) / "models" / "experiments" / args.exp_name
    train_summary = run_lora_pilot_training(
        cfg=cfg,
        train_records=train_recs,
        val_records=val_recs,
        exp_dir=exp_dir,
        max_optimizer_steps=args.steps,
        grad_accum_steps=8,
        eval_every=args.eval_every,
        lr=args.lr,
        max_width_px=1664,
        resume=args.resume,
    )
    logger.info("Pilot training finished: %s", train_summary)

    style_ref = select_clean_style_ref(val_recs or train_recs)
    eval_out = Path(cfg["paths"]["outputs_dir"]) / "fine_tuned" / args.exp_name
    comp_name = "pilot_v2_vs_baseline_unseen.png" if args.exp_name == "emuru_pilot_v2" else f"{args.exp_name}_vs_baseline.png"
    eval_metrics = evaluate_baseline_vs_pilot(
        cfg=cfg,
        test_records=test_recs,
        style_ref=style_ref,
        adapter_dir=Path(train_summary["best_adapter_dir"]),
        out_dir=eval_out,
        comp_image_name=comp_name,
    )
    logger.info("Pilot evaluation finished: %s", {k: v for k, v in eval_metrics.items() if k != "per_prompt"})

    # Include v1 failure record honestly if v1 summary exists
    v1_block = ""
    v1_sum_path = Path(cfg["paths"]["project_root"]) / "models" / "experiments" / "emuru_pilot_v1" / "pilot_training_summary.json"
    v1_eval_path = Path(cfg["paths"]["outputs_dir"]) / "fine_tuned" / "emuru_pilot_v1" / "pilot_eval_metrics.json"
    if v1_sum_path.exists() and v1_eval_path.exists():
        v1s = json.loads(v1_sum_path.read_text(encoding="utf-8"))
        v1e = json.loads(v1_eval_path.read_text(encoding="utf-8"))
        v1_block = f"""## 0. Pilot v1 (`emuru_pilot_v1`) — Failed Collapse & Root-Cause Diagnosis
- **What happened:** Validation MSE decreased (`{v1s['init_val_mse']}` -> `{v1s['best_val_mse']}`), **yet** both Baseline and Pilot v1 collapsed to blank `8 px` outputs (`baseline_cer = {v1e['baseline_cer']:.4f}`, `pilot_cer = {v1e['pilot_cer']:.4f}`) on `outputs/comparisons/pilot_vs_baseline_unseen.png`.
- **Root causes identified via visual inspection:**
  1. `val_records[0]` (`"the system is unstable"`) had ~160 px left and ~200 px trailing white/rule-dot margin, triggering Emuru's `padding_token_threshold` immediately at token 0.
  2. In v1 training, `max_width_px = 1408` caused most paired canvases (`mean 772.5 + 772.5 > 1408`) to fall back to single-line `[line | 96 px white pad]` examples, while unfreezing `vae_to_t5`/`t5_to_vae` at `lr=5e-5` drifted output latents relative to frozen `padding_token`.
- **Fixes applied in Pilot v2 (`{args.exp_name}`):** Component-based `tight_trim_line_image` on all style images, frozen `vae_to_t5`/`t5_to_vae`/`sos` (T5-only LoRA at `lr={args.lr}`), `max_width_px=1664` ensuring true paired continuations (`paired_ratio={train_summary['paired_ratio']:.2%}`), and masked MSE computed strictly on target continuation tokens.

"""

    report_path = Path(cfg["paths"]["project_root"]) / "docs" / "PHASE4_PILOT_REPORT.md"
    md = f"""# Phase 4 Small-Scale Emuru LoRA Pilot Report

{v1_block}## 1. Pilot Training Summary (`{args.exp_name}`)
- **Dataset:** `{len(train_recs)}` train / `{len(val_recs)}` val / `{len(test_recs)}` held-out test verified lines
- **Pretrained baseline preserved:** Loaded read-only from `E:\\project\\models\\hf_cache`
- **Optimizer steps:** `{train_summary['steps_completed']}` (`grad_accum=8`, `lr={args.lr}`, cosine schedule, `paired_ratio={train_summary['paired_ratio']:.2%}`)
- **Elapsed time:** `{train_summary['elapsed_seconds']} s`
- **Step 0 Val MSE:** `{train_summary['init_val_mse']}` -> **Best Val MSE:** `{train_summary['best_val_mse']}`
- **Peak VRAM allocated / reserved:** `{train_summary['peak_vram_allocated_mib']} MiB` / `{train_summary['peak_vram_reserved_mib']} MiB`

## 2. Objective Evaluation: Pretrained Baseline vs. Pilot LoRA (`{eval_metrics['num_eval_prompts']}` Prompts)
- **Style Reference:** `{style_ref['id']}` (`{style_ref['source_pdf']}` p.{style_ref['page']}): `"{style_ref['text']}"`

| Metric | Pretrained Baseline | Pilot LoRA (`{args.exp_name}`) |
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
