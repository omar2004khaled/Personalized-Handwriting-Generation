"""Run a controlled local GPU benchmark + 5-step smoke test of train_emuru_v4.py (NOT full training)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import configure_environment, load_config, set_seed, setup_logging

configure_environment(load_config())

from src.training.train_emuru_v4 import run_emuru_v4_training, run_gpu_benchmark


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    logger = setup_logging(cfg, "v4_smoke_test")

    sp_dir = Path(cfg["paths"]["processed_dir"]) / ("splits_v4" if (Path(cfg["paths"]["processed_dir"]) / "splits_v4" / "train.jsonl").exists() else "splits_v3")
    train_recs = [json.loads(l) for l in (sp_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_recs = [json.loads(l) for l in (sp_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    bench = run_gpu_benchmark(cfg, train_recs, grad_accum_steps=8, max_width_px=1792)
    logger.info("RTX 3060 Benchmark baseline: %s", bench)
    bench_path = Path(cfg["paths"]["outputs_dir"]) / "fine_tuned" / "rtx3060_benchmark.json"
    bench_path.parent.mkdir(parents=True, exist_ok=True)
    bench_path.write_text(json.dumps(bench, indent=2), encoding="utf-8")

    smoke_dir = Path(cfg["paths"]["experiments_dir"]) / "_v4_smoke_check"
    summary = run_emuru_v4_training(
        cfg=cfg,
        train_records=train_recs,
        val_records=val_recs,
        exp_dir=smoke_dir,
        max_optimizer_steps=5,
        grad_accum_steps=4,
        eval_every=5,
        lr=6e-6,
        lora_r=16,
        lora_alpha=16,
        teacher_noise=0.20,
        max_width_px=1792,
        resume=False,
    )
    print("V4 LOCAL 5-STEP SMOKE TEST PASSED:", json.dumps({"benchmark": bench, "smoke_summary": summary}, indent=2))


if __name__ == "__main__":
    main()
