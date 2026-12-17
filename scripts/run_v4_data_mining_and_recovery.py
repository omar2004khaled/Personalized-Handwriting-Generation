"""Step 2: Recover damaged/clipped/bordered crops, OCR remaining v2 candidates, and categorize A/B/C."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import configure_environment, load_config, setup_logging

configure_environment(load_config())

from src.handwriting_extraction.crop_recovery import recover_damaged_crop_from_page
from src.handwriting_extraction.v4_cleaner import analyze_line_quality
from src.pdf_processing.inventory import compute_dhash, hamming_distance
from src.transcription.chunked_ocr import (
    ChunkedLocalTrOCR,
    compute_dual_ocr_agreement,
    detect_math_or_uncertainty,
)


def _render_recovery_qa(recovered_examples: List[Dict[str, Any]], out_path: Path) -> None:
    """Render before/after side-by-side comparison of recovered damaged crops."""
    if not recovered_examples:
        return
    picks = recovered_examples[:: max(1, len(recovered_examples) // 14)][:14]
    canvas = Image.new("RGB", (1340, 36 + 150 * len(picks)), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text(
        (10, 8),
        f"V4 Crop Recovery QA (N={len(recovered_examples)} recovered): Original Damaged Crop vs Recovered Clean Crop",
        fill="black",
        font=font,
    )
    for i, r in enumerate(picks):
        y = 34 + i * 150
        orig_p = Path(r.get("orig_image") or "")
        rec_p = Path(r.get("image") or "")
        draw.text(
            (10, y),
            f"[{i+1}] {r['id']} | method={r.get('recovery_method')} | before={r.get('quality_before_flags')} -> after={r.get('quality_after_flags')}",
            fill="navy",
            font=font,
        )
        if orig_p.exists():
            oim = Image.open(orig_p).convert("RGB")
            oh64 = oim.resize((max(8, int(round(oim.width * (64.0 / max(1, oim.height))))), 64), Image.Resampling.LANCZOS)
            draw.text((10, y + 14), "BEFORE:", fill="darkred", font=font)
            canvas.paste(oh64.crop((0, 0, min(oh64.width, 1220), 64)), (70, y + 14))
        if rec_p.exists():
            rim = Image.open(rec_p).convert("RGB")
            draw.text((10, y + 82), "AFTER:", fill="darkgreen", font=font)
            canvas.paste(rim.crop((0, 0, min(rim.width, 1220), 64)), (70, y + 82))
        draw.line([(0, y + 148), (1340, y + 148)], fill=(215, 215, 215), width=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    cfg = load_config()
    logger = setup_logging(cfg, "v4_data_mining_recovery")
    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    rec_raw_dir = Path(cfg["paths"]["processed_dir"]) / "v4_recovered" / "lines_raw"
    rec_h64_dir = Path(cfg["paths"]["processed_dir"]) / "v4_recovered" / "lines_h64"
    rec_raw_dir.mkdir(parents=True, exist_ok=True)
    rec_h64_dir.mkdir(parents=True, exist_ok=True)

    # Strictly exclude all 23 held-out test PDFs from any new extraction/recovery
    test_rows = [json.loads(l) for l in (Path(cfg["paths"]["processed_dir"]) / "splits_v3" / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    test_pdfs = {r["source_pdf"] for r in test_rows}

    # Existing verified IDs + normalized hashes to track verified vs remaining
    final_v3 = [json.loads(l) for l in (manifests_dir / "final_verified_dataset_v3.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    verified_ids = {r["id"] for r in final_v3}
    verified_hashes = [compute_dhash(Image.open(r["image"])) for r in final_v3 if Path(r["image"]).exists()]

    # Load all existing manifests
    v2_all_cand = {r["id"]: r for r in (json.loads(l) for l in (manifests_dir / "v2_candidate_lines.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    v2_ocr = [json.loads(l) for l in (manifests_dir / "v2_ocr_candidates.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    v2_ver_rows = [json.loads(l) for l in (manifests_dir / "verified_dataset.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    v2_ver_ids = {r["id"] for r in v2_ver_rows}

    v3_ocr = [json.loads(l) for l in (manifests_dir / "v3_new180_ocr.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    v3_ver_rows = [json.loads(l) for l in (manifests_dir / "v3_new180_verified.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    v3_ver_ids = {r["id"] for r in v3_ver_rows}

    # 1. Collect all previously rejected bad_segmentation rows (excl test PDFs) for damaged crop recovery!
    recovery_targets: List[Dict[str, Any]] = []
    for r in v2_ver_rows + v3_ver_rows:
        if r.get("status") == "rejected" and r.get("reject_reason") == "bad_segmentation" and r.get("source_pdf") not in test_pdfs:
            base = dict(v2_all_cand.get(r["id"], r))
            base.update({k: v for k, v in r.items() if v not in (None, "")})
            recovery_targets.append(base)

    logger.info("Attempting crop recovery on %d previously rejected bad_segmentation items (excl test PDFs)...", len(recovery_targets))
    recovered_badseg: List[Dict[str, Any]] = []
    unrecovered_badseg: List[Dict[str, Any]] = []

    for idx, rec in enumerate(recovery_targets, start=1):
        res = recover_damaged_crop_from_page(rec, rec_raw_dir, rec_h64_dir, target_height=64)
        if res["recovered"]:
            r_new = dict(rec)
            r_new["orig_image"] = res["orig_image"]
            r_new["raw_image"] = res["raw_image"]
            r_new["image"] = res["image"]
            r_new["width_h64"] = res["width_h64"]
            r_new["is_recovered"] = True
            r_new["recovery_method"] = res["method"]
            r_new["used_page_reseg"] = res["used_page_reseg"]
            r_new["quality_before_flags"] = res["quality_before"]["quality_flags"]
            r_new["quality_after_flags"] = res["quality_after"]["quality_flags"]
            r_new["quality_metrics"] = res["quality_after"]
            # Clear old rejection fields so it enters OCR & fresh verification cleanly
            r_new["status"] = "unreviewed"
            r_new["verified"] = False
            r_new["reject_reason"] = None
            recovered_badseg.append(r_new)
        else:
            r_fail = dict(rec)
            r_fail["recovery_attempted"] = True
            r_fail["recovery_fail_reason"] = res.get("reason")
            r_fail["quality_before_flags"] = res.get("quality_before", {}).get("quality_flags", [])
            unrecovered_badseg.append(r_fail)
        if idx % 100 == 0:
            logger.info("Recovery progress %d/%d | recovered=%d", idx, len(recovery_targets), len(recovered_badseg))

    logger.info(
        "Damaged bad_segmentation recovery done: recovered=%d / %d (page_reseg=%d)",
        len(recovered_badseg),
        len(recovery_targets),
        sum(1 for r in recovered_badseg if r.get("used_page_reseg")),
    )

    # 2. Screen the 4,591 never-OCR'd v2_candidate_lines (excl test PDFs) with multi-signal quality pipeline
    v2_ocr_ids = {r["id"] for r in v2_ocr}
    unocr_v2 = [r for rid, r in v2_all_cand.items() if rid not in v2_ocr_ids and r.get("source_pdf") not in test_pdfs]
    logger.info("Running multi-signal quality analysis on %d never-OCR'd v2 candidates (excl test PDFs)...", len(unocr_v2))

    clean_unocr_v2: List[Dict[str, Any]] = []
    recovered_unocr_v2: List[Dict[str, Any]] = []
    rejected_unocr_v2: List[Dict[str, Any]] = []

    for r in unocr_v2:
        p = Path(r.get("image") or "")
        if not p.exists():
            continue
        qm = analyze_line_quality(np.asarray(Image.open(p).convert("L"), dtype=np.uint8))
        flags = set(qm["quality_flags"])
        if qm["is_clean"]:
            rr = dict(r)
            rr["quality_metrics"] = qm
            rr["is_recovered"] = False
            clean_unocr_v2.append(rr)
        elif flags & {"border_bar", "clipped_vertical"} and not (flags & {"empty", "low_ink", "faint", "merged_multiline"}):
            res = recover_damaged_crop_from_page(r, rec_raw_dir, rec_h64_dir, target_height=64)
            if res["recovered"]:
                rr = dict(r)
                rr["orig_image"] = res["orig_image"]
                rr["raw_image"] = res["raw_image"]
                rr["image"] = res["image"]
                rr["width_h64"] = res["width_h64"]
                rr["is_recovered"] = True
                rr["recovery_method"] = res["method"]
                rr["used_page_reseg"] = res["used_page_reseg"]
                rr["quality_before_flags"] = res["quality_before"]["quality_flags"]
                rr["quality_after_flags"] = res["quality_after"]["quality_flags"]
                rr["quality_metrics"] = res["quality_after"]
                recovered_unocr_v2.append(rr)
            else:
                rr = dict(r)
                rr["quality_metrics"] = qm
                rr["category_v4"] = "C_rejected"
                rr["reject_reason_auto"] = ",".join(qm["quality_flags"])
                rejected_unocr_v2.append(rr)
        else:
            rr = dict(r)
            rr["quality_metrics"] = qm
            rr["category_v4"] = "C_rejected"
            rr["reject_reason_auto"] = ",".join(qm["quality_flags"])
            rejected_unocr_v2.append(rr)

    logger.info(
        "Un-OCR'd v2 screening: clean=%d | recovered=%d | rejected_quality=%d",
        len(clean_unocr_v2),
        len(recovered_unocr_v2),
        len(rejected_unocr_v2),
    )

    # 3. Also attempt recovery on border-contaminated items inside already-OCR'd unreviewed v2+v3 pool
    existing_unrev = [
        {**r, "pool_origin": "v2_unreviewed"}
        for r in v2_ocr
        if r["id"] not in v2_ver_ids and r.get("source_pdf") not in test_pdfs
    ] + [
        {**r, "pool_origin": "v3_unreviewed"}
        for r in v3_ocr
        if r["id"] not in v3_ver_ids and r.get("source_pdf") not in test_pdfs
    ]

    recovered_existing_unrev: List[Dict[str, Any]] = []
    still_existing_unrev: List[Dict[str, Any]] = []
    for r in existing_unrev:
        p = Path(r.get("image") or "")
        if not p.exists():
            continue
        qm = analyze_line_quality(np.asarray(Image.open(p).convert("L"), dtype=np.uint8))
        r_copy = dict(r)
        r_copy["quality_metrics"] = qm
        flags = set(qm["quality_flags"])
        if flags & {"border_bar", "clipped_vertical"} and not (flags & {"empty", "low_ink", "faint", "merged_multiline"}):
            res = recover_damaged_crop_from_page(r, rec_raw_dir, rec_h64_dir, target_height=64)
            if res["recovered"]:
                r_copy["orig_image"] = res["orig_image"]
                r_copy["raw_image"] = res["raw_image"]
                r_copy["image"] = res["image"]
                r_copy["width_h64"] = res["width_h64"]
                r_copy["is_recovered"] = True
                r_copy["recovery_method"] = res["method"]
                r_copy["used_page_reseg"] = res["used_page_reseg"]
                r_copy["quality_before_flags"] = res["quality_before"]["quality_flags"]
                r_copy["quality_after_flags"] = res["quality_after"]["quality_flags"]
                r_copy["quality_metrics"] = res["quality_after"]
                recovered_existing_unrev.append(r_copy)
                continue
        r_copy["is_recovered"] = False
        still_existing_unrev.append(r_copy)

    logger.info(
        "Existing unreviewed pool screened (%d): recovered_borders=%d | unchanged=%d",
        len(existing_unrev),
        len(recovered_existing_unrev),
        len(still_existing_unrev),
    )

    all_recovered = recovered_badseg + recovered_unocr_v2 + recovered_existing_unrev
    _render_recovery_qa(all_recovered, Path(cfg["paths"]["outputs_dir"]) / "comparisons" / "v4_recovery_qa.png")

    # 4. Run chunked local TrOCR-large + TrOCR-base on all newly recovered + never-OCR'd clean v2 items!
    to_ocr = recovered_badseg + recovered_unocr_v2 + clean_unocr_v2 + recovered_existing_unrev
    logger.info("Running local chunked TrOCR-large + TrOCR-base on %d recovered/new candidates...", len(to_ocr))
    t0 = time.time()
    if to_ocr:
        ocr_large = ChunkedLocalTrOCR("microsoft/trocr-large-handwritten", device="cuda")
        large_res = ocr_large.transcribe_lines([r["image"] for r in to_ocr], chunk_batch_size=16)
        ocr_large.unload()

        base_idx = []
        base_paths = []
        for i, (cand, lr) in enumerate(zip(to_ocr, large_res)):
            chk = detect_math_or_uncertainty(lr["text"], lr["conf_mean"], lr["conf_min"])
            if not chk["is_hallucination"] and sum(ch.isalpha() for ch in chk["cleaned_text"]) >= 6:
                base_idx.append(i)
                base_paths.append(cand["image"])
        base_map: Dict[int, str] = {}
        if base_paths:
            ocr_base = ChunkedLocalTrOCR("microsoft/trocr-base-handwritten", device="cuda")
            base_res = ocr_base.transcribe_lines(base_paths, chunk_batch_size=24)
            ocr_base.unload()
            for ii, br in zip(base_idx, base_res):
                base_map[ii] = br["text"]

        for i, (cand, lr) in enumerate(zip(to_ocr, large_res)):
            tb = base_map.get(i)
            agree = compute_dual_ocr_agreement(lr["text"], tb) if tb is not None else cand.get("dual_ocr_agreement")
            chk = detect_math_or_uncertainty(lr["text"], lr["conf_mean"], lr["conf_min"], agree)
            cand["text_ocr"] = chk["cleaned_text"]
            cand["text_ocr_base"] = tb
            cand["ocr_confidence"] = lr["conf_mean"]
            cand["ocr_conf_min"] = lr["conf_min"]
            cand["ocr_chunks"] = lr["num_chunks"]
            cand["dual_ocr_agreement"] = agree
            cand["is_equation"] = chk["is_equation"]
            cand["is_hallucination"] = chk["is_hallucination"]
            cand["is_uncertain"] = chk["is_uncertain"]
            cand["ocr_bucket"] = chk["ocr_bucket"]
            cand.setdefault("pool_origin", "v2_newly_ocrd" if not cand.get("is_recovered") else "v4_recovered")

    ocr_elapsed = round(time.time() - t0, 1)

    # 5. Global A / B / C categorization and perceptual duplicate warning check
    combined_unreviewed = to_ocr + still_existing_unrev
    categorized: List[Dict[str, Any]] = []
    rejected_c: List[Dict[str, Any]] = list(rejected_unocr_v2) + [
        {**r, "category_v4": "C_rejected", "reject_reason_auto": r.get("recovery_fail_reason", "bad_segmentation")}
        for r in unrecovered_badseg
    ]

    cat_counts = {"A_high_confidence": 0, "B_needs_human_verification": 0, "C_rejected": len(rejected_c)}
    seen_pool_hashes: List[int] = list(verified_hashes)

    for r in combined_unreviewed:
        qm = r.get("quality_metrics", {})
        flags = set(qm.get("quality_flags", []))
        conf = float(r.get("ocr_confidence") or 0.0)
        agree = r.get("dual_ocr_agreement")
        agree_val = float(agree) if agree is not None else 0.0
        txt = r.get("text_ocr") or ""
        n_alpha = sum(c.isalpha() for c in txt)

        # Check near-duplicate perceptual hash warning against existing verified + earlier candidates
        img_p = Path(r["image"])
        dh = compute_dhash(Image.open(img_p)) if img_p.exists() else None
        dup_warn = False
        if dh is not None:
            if any(hamming_distance(dh, h) <= 3 for h in seen_pool_hashes):
                dup_warn = True
            else:
                seen_pool_hashes.append(dh)

        r["duplicate_warning"] = dup_warn
        r["dhash"] = str(dh) if dh is not None else None

        if (
            r.get("is_hallucination")
            or ("empty" in flags)
            or ("low_ink" in flags)
            or ("faint" in flags)
            or ("merged_multiline" in flags)
            or ("thin_rule_or_fragment" in flags)
            or len(txt) < 4
        ):
            reason = "hallucination" if r.get("is_hallucination") else (",".join(sorted(flags - {"clean"})) or "short_noise")
            r["category_v4"] = "C_rejected"
            r["review_reason"] = reason
            rejected_c.append(r)
            cat_counts["C_rejected"] += 1
        elif qm.get("is_clean") and not r.get("is_equation") and agree_val >= 0.72 and conf >= 0.65 and n_alpha >= 10:
            r["category_v4"] = "A_high_confidence"
            r["review_reason"] = "recovered_clean" if r.get("is_recovered") else "high_conf_clean_prose"
            categorized.append(r)
            cat_counts["A_high_confidence"] += 1
        else:
            reasons = []
            if r.get("is_recovered"):
                reasons.append("recovered")
            if r.get("is_equation"):
                reasons.append("equation_flag")
            if not qm.get("is_clean"):
                reasons.append(",".join(sorted(flags - {"clean"})))
            if agree is None or agree_val < 0.72:
                reasons.append("ocr_disagreement")
            if conf < 0.65:
                reasons.append("low_ocr_conf")
            if any(c.isdigit() for c in txt):
                reasons.append("contains_digits")
            r["category_v4"] = "B_needs_human_verification"
            r["review_reason"] = " | ".join(reasons) if reasons else "verify_transcription"
            categorized.append(r)
            cat_counts["B_needs_human_verification"] += 1

    # Preserve historical non-bad_segmentation rejected rows too in preserved manifest
    hist_other_rej = [
        {**r, "category_v4": "C_rejected", "reject_reason_auto": r.get("reject_reason")}
        for r in (v2_ver_rows + v3_ver_rows)
        if r.get("status") == "rejected" and r.get("reject_reason") != "bad_segmentation"
    ]
    rejected_all = rejected_c + hist_other_rej

    (manifests_dir / "v4_all_candidates_categorized.jsonl").write_text(
        "\n".join(json.dumps(x) for x in categorized) + "\n", encoding="utf-8"
    )
    (manifests_dir / "v4_rejected_preserved.jsonl").write_text(
        "\n".join(json.dumps(x) for x in rejected_all) + "\n", encoding="utf-8"
    )

    summary = {
        "heldout_test_pdfs_excluded": len(test_pdfs),
        "bad_segmentation_recovery_attempted": len(recovery_targets),
        "bad_segmentation_recovered": len(recovered_badseg),
        "unocr_v2_examined": len(unocr_v2),
        "unocr_v2_clean": len(clean_unocr_v2),
        "unocr_v2_recovered": len(recovered_unocr_v2),
        "existing_unrev_recovered_borders": len(recovered_existing_unrev),
        "total_recovered_crops": len(all_recovered),
        "recovered_via_page_trace_reseg": sum(1 for r in all_recovered if r.get("used_page_reseg")),
        "ocr_newly_processed": len(to_ocr),
        "ocr_elapsed_seconds": ocr_elapsed,
        "categorization_counts": cat_counts,
        "duplicate_warnings_flagged": sum(1 for r in categorized if r.get("duplicate_warning")),
        "historical_other_rejected_preserved": len(hist_other_rej),
        "recovery_qa_image": str(Path(cfg["paths"]["outputs_dir"]) / "comparisons" / "v4_recovery_qa.png"),
    }
    (manifests_dir / "v4_recovery_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    rep = Path(cfg["paths"]["project_root"]) / "docs" / "V4_RECOVERY_AND_REJECTION_REPORT.md"
    rep.write_text(
        f"""# V4 Data Mining, Crop Recovery & Rejection Report

## 1. Recovery & Full-Pool Screening Summary
- **Held-out Test PDFs Strictly Excluded (`0` leakage):** `{summary['heldout_test_pdfs_excluded']}` source PDFs
- **Previously Rejected `bad_segmentation` Crops Audited for Recovery:** `{summary['bad_segmentation_recovery_attempted']}`
  - **Successfully Recovered:** `{summary['bad_segmentation_recovered']}`
- **Never-OCR'd `v2_candidate_lines` Screened (`excl. test PDFs`):** `{summary['unocr_v2_examined']}`
  - Clean directly: `{summary['unocr_v2_clean']}`
  - Recovered from border/clipping defects: `{summary['unocr_v2_recovered']}`
  - Auto-rejected (empty/low-ink/faint/multiline): `{len(rejected_unocr_v2)}`
- **Existing Unreviewed Pool Border-Bar Recoveries:** `{summary['existing_unrev_recovered_borders']}`
- **Total Damaged Crops Recovered:** **`{summary['total_recovered_crops']}`** (`{summary['recovered_via_page_trace_reseg']}` via canonical page-trace expanded re-segmentation; remaining via V4 edge-bar stripping + stroke-preserving whitening)

## 2. Newly Run Local OCR & Global Categorization (A / B / C)
- **Newly OCR'd Candidates (`TrOCR-large` + `TrOCR-base`):** `{summary['ocr_newly_processed']}` (`{summary['ocr_elapsed_seconds']} s`)
- **Category A — High-Confidence Candidates (`A_high_confidence`):** `{cat_counts['A_high_confidence']}`
- **Category B — Needs Human Verification (`B_needs_human_verification`):** `{cat_counts['B_needs_human_verification']}`
- **Category C — Rejected (Preserved in `v4_rejected_preserved.jsonl`, Never Deleted):** `{cat_counts['C_rejected']}` (+ `{len(hist_other_rej)}` historical non-segmentation rejections preserved)
- **Perceptual Duplicate Warnings (`dHash <= 3`):** `{summary['duplicate_warnings_flagged']}`

## 3. Visual Recovery QA
- Rendered side-by-side before/after comparison at `outputs/comparisons/v4_recovery_qa.png`.
""",
        encoding="utf-8",
    )
    logger.info("Step 2 complete: %s", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
