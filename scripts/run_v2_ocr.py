"""Run Step 3: Chunked multi-pass local TrOCR (large + base cross-check) on v2 candidate lines."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import configure_environment, load_config, set_seed, setup_logging

configure_environment(load_config())

from src.transcription.chunked_ocr import (
    ChunkedLocalTrOCR,
    compute_dual_ocr_agreement,
    detect_math_or_uncertainty,
)


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    logger = setup_logging(cfg, "v2_ocr")

    paths = cfg["paths"]
    manifests_dir = Path(paths["manifests_dir"])
    cand_path = manifests_dir / "v2_candidate_lines.jsonl"
    if not cand_path.exists():
        raise FileNotFoundError(f"Missing {cand_path}. Run scripts/run_v2_preprocessing.py first.")

    candidates = [json.loads(l) for l in cand_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Prioritize clean medium-to-full prose lines (higher glyph count, moderate contrast, non-split or clean split)
    scored_pool = sorted(
        candidates,
        key=lambda r: (
            1 if 260 <= r["width_h64"] <= 1050 else 0,
            min(r.get("glyph_components", 0), 80),
            r.get("contrast_h64", 0.0),
        ),
        reverse=True,
    )

    # Benchmark chunked trocr-large on 24 lines first
    ocr_large = ChunkedLocalTrOCR("microsoft/trocr-large-handwritten", device="cuda")
    bench_pool = scored_pool[:24]
    tb0 = time.time()
    bench_res = ocr_large.transcribe_lines([r["image"] for r in bench_pool], chunk_batch_size=12)
    bench_dt = max(0.05, time.time() - tb0)
    sec_per_line = bench_dt / len(bench_pool)
    logger.info(
        "Chunked TrOCR-large benchmark: 24 lines in %.2fs (%.3fs/line). Projected for %d lines: %.1fs",
        bench_dt,
        sec_per_line,
        len(scored_pool),
        sec_per_line * len(scored_pool),
    )

    # Cap primary pass to ~2200 top prose-like lines if full pool > 10 min, otherwise run all
    max_target_sec = 540.0
    if sec_per_line * len(scored_pool) <= max_target_sec:
        target_pool = scored_pool
    else:
        cap = min(len(scored_pool), max(1200, int(max_target_sec / sec_per_line)))
        target_pool = scored_pool[:cap]
        logger.info("Running chunked TrOCR-large on top %d prioritized candidate lines.", len(target_pool))

    # Store benchmark results and transcribe remaining target_pool in batches of 64 lines
    out_rows: List[Dict[str, Any]] = []
    for r, res in zip(bench_pool, bench_res):
        r_copy = dict(r)
        r_copy["text_ocr_large"] = res["text"]
        r_copy["conf_large_mean"] = res["conf_mean"]
        r_copy["conf_large_min"] = res["conf_min"]
        r_copy["num_chunks"] = res["num_chunks"]
        out_rows.append(r_copy)

    t_ocr0 = time.time()
    for start in range(24, len(target_pool), 64):
        batch = target_pool[start : start + 64]
        res_list = ocr_large.transcribe_lines([r["image"] for r in batch], chunk_batch_size=12)
        for r, res in zip(batch, res_list):
            r_copy = dict(r)
            r_copy["text_ocr_large"] = res["text"]
            r_copy["conf_large_mean"] = res["conf_mean"]
            r_copy["conf_large_min"] = res["conf_min"]
            r_copy["num_chunks"] = res["num_chunks"]
            out_rows.append(r_copy)
        if (start + 64) % 256 < 64 or (start + 64) >= len(target_pool):
            logger.info("TrOCR-large progress: %d/%d lines", min(start + 64, len(target_pool)), len(target_pool))

    ocr_large.unload()

    # Initial classification before dual-OCR cross-check
    for r in out_rows:
        flags = detect_math_or_uncertainty(r["text_ocr_large"], r["conf_large_mean"], r["conf_large_min"])
        r.update(flags)
        r["text_ocr"] = flags["cleaned_text"]
        r["ocr_confidence"] = r["conf_large_mean"]
        r["text_ocr_base"] = ""
        r["dual_ocr_agreement"] = None
        r["verified"] = False

    # Secondary agreement pass using cached trocr-base on top non-equation prose candidates
    cross_pool = [
        r for r in out_rows if not r["is_equation"] and not r["is_hallucination"] and r["conf_large_mean"] >= 0.58
    ]
    cross_pool.sort(key=lambda x: x["conf_large_mean"], reverse=True)
    cross_pool = cross_pool[:800]

    if cross_pool:
        ocr_base = ChunkedLocalTrOCR("microsoft/trocr-base-handwritten", device="cuda")
        for start in range(0, len(cross_pool), 64):
            batch = cross_pool[start : start + 64]
            base_res = ocr_base.transcribe_lines([r["image"] for r in batch], chunk_batch_size=16)
            for r, b_res in zip(batch, base_res):
                r["text_ocr_base"] = b_res["text"]
                agree = compute_dual_ocr_agreement(r["text_ocr_large"], b_res["text"])
                r["dual_ocr_agreement"] = agree
                flags = detect_math_or_uncertainty(
                    r["text_ocr_large"], r["conf_large_mean"], r["conf_large_min"], agreement=agree
                )
                r.update(flags)
        ocr_base.unload()

    out_manifest = manifests_dir / "v2_ocr_candidates.jsonl"
    with out_manifest.open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")

    bucket_counts: Dict[str, int] = {}
    confs = [r["conf_large_mean"] for r in out_rows]
    eq_cnt = sum(1 for r in out_rows if r["is_equation"])
    for r in out_rows:
        b = r["ocr_bucket"]
        bucket_counts[b] = bucket_counts.get(b, 0) + 1

    summary = {
        "total_v2_candidates": len(candidates),
        "ocr_processed": len(out_rows),
        "dual_ocr_crosschecked": len(cross_pool),
        "elapsed_seconds": round(time.time() - t_ocr0, 1),
        "bucket_counts": bucket_counts,
        "equation_flagged_count": eq_cnt,
        "conf_mean_p10_p50_p90": [round(float(x), 4) for x in np.percentile(confs, [10, 50, 90])] if confs else [],
    }
    (manifests_dir / "v2_ocr_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Step 3 OCR summary: %s", summary)


if __name__ == "__main__":
    main()
