"""Run fair 40-prompt multi-metric evaluation across Baseline, Pilot v2, Pilot v3 (and optional Emuru v4)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import configure_environment, load_config, set_seed, setup_logging

configure_environment(load_config())

from src.evaluation.evaluate_comprehensive import run_comprehensive_40_eval


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v4_adapter", type=str, default=None, help="Optional path to Emuru v4 best_adapter")
    parser.add_argument("--merge_lora", action="store_true", default=True)
    args = parser.parse_args()

    cfg = load_config()
    set_seed(cfg["seed"])
    logger = setup_logging(cfg, "eval40_comprehensive")

    splits_dir = Path(cfg["paths"]["processed_dir"]) / ("splits_v4" if (Path(cfg["paths"]["processed_dir"]) / "splits_v4" / "val.jsonl").exists() else "splits_v3")
    val_recs = [json.loads(l) for l in (splits_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    test_recs = [json.loads(l) for l in (splits_dir / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    exp_dir = Path(cfg["paths"]["experiments_dir"])
    specs = [
        ("baseline", None, False),
        ("pilot_v2", exp_dir / "emuru_pilot_v2" / "best_adapter", args.merge_lora),
        ("pilot_v3", exp_dir / "emuru_pilot_v3" / "best_adapter", args.merge_lora),
    ]
    if args.v4_adapter and Path(args.v4_adapter).exists():
        specs.append(("emuru_v4", Path(args.v4_adapter), args.merge_lora))
    elif (exp_dir / "emuru_v4" / "best_adapter").exists():
        specs.append(("emuru_v4", exp_dir / "emuru_v4" / "best_adapter", args.merge_lora))

    out_dir = Path(cfg["paths"]["outputs_dir"]) / "fine_tuned" / "eval40"
    comp_dir = Path(cfg["paths"]["outputs_dir"]) / "comparisons"
    report = run_comprehensive_40_eval(cfg, val_recs, test_recs, specs, out_dir, comp_dir, max_new_tokens=232)
    logger.info("40-prompt summary:\n%s", json.dumps(report["summary"], indent=2))
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
