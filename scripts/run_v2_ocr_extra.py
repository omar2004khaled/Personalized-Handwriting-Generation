"""Run chunked TrOCR-large + TrOCR-base cross-check on remaining 1,600 high-contrast candidate lines."""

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
    logger = setup_logging(cfg, "v2_ocr_extra")

    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    all_c = [json.loads(l) for l in (manifests_dir / "v2_candidate_lines.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    existing = [json.loads(l) for l in (manifests_dir / "v2_ocr_candidates.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ocred_ids = {r["id"] for r in existing}

    rem = [
        r
        for r in all_c
        if r["id"] not in ocred_ids
        and 260 <= r["width_h64"] <= 1050
        and r.get("glyph_components", 0) >= 18
        and r.get("contrast_h64", 0.0) >= 120.0
    ]
    rem.sort(key=lambda r: (min(r.get("glyph_components", 0), 80), r.get("contrast_h64", 0.0)), reverse=True)
    logger.info("Processing %d remaining high-contrast candidate lines...", len(rem))

    t0 = time.time()
    ocr_large = ChunkedLocalTrOCR("microsoft/trocr-large-handwritten", device="cuda")
    new_rows: List[Dict[str, Any]] = []
    for start in range(0, len(rem), 64):
        batch = rem[start : start + 64]
        res_list = ocr_large.transcribe_lines([r["image"] for r in batch], chunk_batch_size=12)
        for r, res in zip(batch, res_list):
            rc = dict(r)
            rc["text_ocr_large"] = res["text"]
            rc["conf_large_mean"] = res["conf_mean"]
            rc["conf_large_min"] = res["conf_min"]
            rc["num_chunks"] = res["num_chunks"]
            flags = detect_math_or_uncertainty(res["text"], res["conf_mean"], res["conf_min"])
            rc.update(flags)
            rc["text_ocr"] = flags["cleaned_text"]
            rc["ocr_confidence"] = res["conf_mean"]
            rc["text_ocr_base"] = ""
            rc["dual_ocr_agreement"] = None
            rc["verified"] = False
            new_rows.append(rc)
        if (start + 64) % 320 < 64 or (start + 64) >= len(rem):
            logger.info("Extra TrOCR-large progress: %d/%d", min(start + 64, len(rem)), len(rem))
    ocr_large.unload()

    cross_pool = [r for r in new_rows if not r["is_equation"] and not r["is_hallucination"] and r["conf_large_mean"] >= 0.58]
    cross_pool.sort(key=lambda x: x["conf_large_mean"], reverse=True)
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

    combined = existing + new_rows
    (manifests_dir / "v2_ocr_candidates.jsonl").write_text(
        "\n".join(json.dumps(r) for r in combined) + "\n", encoding="utf-8"
    )

    bucket_counts: Dict[str, int] = {}
    confs = [r["conf_large_mean"] for r in combined]
    for r in combined:
        b = r["ocr_bucket"]
        bucket_counts[b] = bucket_counts.get(b, 0) + 1

    summary = {
        "total_v2_candidates": len(all_c),
        "ocr_processed": len(combined),
        "dual_ocr_crosschecked": sum(1 for r in combined if r.get("dual_ocr_agreement") is not None),
        "extra_elapsed_seconds": round(time.time() - t0, 1),
        "bucket_counts": bucket_counts,
        "equation_flagged_count": sum(1 for r in combined if r["is_equation"]),
        "conf_mean_p10_p50_p90": [round(float(x), 4) for x in np.percentile(confs, [10, 50, 90])],
    }
    (manifests_dir / "v2_ocr_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Updated OCR summary: %s", summary)


if __name__ == "__main__":
    main()
