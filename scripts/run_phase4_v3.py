"""Step 6: Train emuru_pilot_v3 up to 500 steps on final combined splits_v3."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import configure_environment, load_config, set_seed, setup_logging

configure_environment(load_config())

from src.training.train_emuru_lora import run_lora_v3_training


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", type=str, default="emuru_pilot_v3")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--eval_every", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max_width_px", type=int, default=1792)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    set_seed(cfg["seed"])
    logger = setup_logging(cfg, f"phase4_{args.exp_name}")

    readiness = Path(cfg["paths"]["project_root"]) / "docs" / "V3_DATASET_READINESS.md"
    if not readiness.exists():
        raise RuntimeError(f"Missing dataset readiness report: {readiness}")

    splits_dir = Path(cfg["paths"]["processed_dir"]) / "splits_v3"
    train_recs = [json.loads(l) for l in (splits_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_recs = [json.loads(l) for l in (splits_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    exp_dir = Path(cfg["paths"]["experiments_dir"]) / args.exp_name
    summary = run_lora_v3_training(
        cfg=cfg,
        train_records=train_recs,
        val_records=val_recs,
        exp_dir=exp_dir,
        max_optimizer_steps=args.steps,
        grad_accum_steps=8,
        eval_every=args.eval_every,
        lr=args.lr,
        lora_r=16,
        lora_alpha=32,
        max_width_px=args.max_width_px,
        multi_target_prob=0.30,
        eval_max_new_tokens=224,
        resume=args.resume,
    )
    logger.info("%s training finished: %s", args.exp_name, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
