"""Run Phase 2: Line extraction across canonical pages + local TrOCR transcription probe."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import configure_environment, load_config, set_seed, setup_logging

configure_environment(load_config())

from src.handwriting_extraction.line_extractor import extract_lines_from_page
from src.transcription.local_ocr import LocalTrOCR, classify_ocr_sample


def make_contact_sheet(
    rows: List[Dict[str, Any]],
    out_path: Path,
    max_items: int = 24,
) -> None:
    """Create a readable visual grid of extracted h64 lines with OCR text and confidence."""
    picked = rows[:max_items]
    if not picked:
        return
    panel_w = 1100
    row_h = 92
    canvas = Image.new("RGB", (panel_w, row_h * len(picked) + 30), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((10, 6), "Extracted Clean Handwriting Lines (h64) + Local TrOCR Probe (unverified)", fill="black", font=font)

    for i, r in enumerate(picked):
        y = 28 + i * row_h
        im = Image.open(r["image"]).convert("RGB")
        # Crop display width to max 680 px so caption fits cleanly on right
        disp_w = min(im.width, 660)
        canvas.paste(im.crop((0, 0, disp_w, im.height)), (10, y + 4))
        label = (
            f"[{r['category']} | conf={r['ocr_confidence']:.2f} | w={r['width_h64']}] "
            f"{r['source_pdf']} p{r['page']}#L{r['line_idx']}\n"
            f"OCR: {r['text_ocr'][:95]}"
        )
        draw.text((685, y + 10), label, fill="navy", font=font)
        draw.line([(0, y + row_h - 1), (panel_w, y + row_h - 1)], fill=(220, 220, 220), width=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    cfg = load_config()
    configure_environment(cfg)
    set_seed(cfg["seed"])
    logger = setup_logging(cfg, "phase2_extract")

    paths = cfg["paths"]
    ds = cfg["dataset"]
    ocr_cfg = cfg["ocr"]

    pages_manifest = Path(paths["manifests_dir"]) / "pages_manifest.jsonl"
    if not pages_manifest.exists():
        raise FileNotFoundError(f"Missing {pages_manifest}. Run scripts/run_phase1_audit.py first.")

    pages = [json.loads(line) for line in pages_manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    logger.info("Extracting handwriting lines from %d canonical pages...", len(pages))

    raw_dir = Path(paths["extracted_lines_dir"]) / "raw"
    h64_dir = Path(paths["extracted_lines_dir"]) / "h64"

    all_records: List[Dict[str, Any]] = []
    status_counts: Dict[str, int] = {}
    t0 = time.time()

    for idx, p in enumerate(pages, start=1):
        lines, meta = extract_lines_from_page(
            page_img_path=Path(p["page_image"]),
            raw_out_dir=raw_dir,
            h64_out_dir=h64_dir,
            target_height=ds["target_line_height"],
            min_aspect_ratio=ds["min_line_aspect_ratio"],
            save_rejected=False,
        )
        for l in lines:
            status_counts[l.status] = status_counts.get(l.status, 0) + 1
            if l.status == "clean":
                all_records.append(
                    {
                        "image": l.h64_image_path,
                        "raw_image": l.raw_image_path,
                        "text_ocr": "",
                        "ocr_confidence": 0.0,
                        "category": "pending_ocr",
                        "source_pdf": p["source_pdf"],
                        "page": p["page"],
                        "line_idx": l.line_idx,
                        "width_h64": l.h64_w,
                        "raw_w": l.raw_w,
                        "raw_h": l.raw_h,
                        "aspect_ratio": l.aspect_ratio,
                        "ink_ratio": l.ink_ratio,
                        "contrast": l.contrast,
                        "writer_id": ds["writer_id"],
                        "verified": False,
                    }
                )
        if idx % 50 == 0 or idx == len(pages):
            logger.info("Processed %d/%d pages | clean lines so far: %d", idx, len(pages), len(all_records))

    logger.info(
        "Line extraction done in %.1fs | Status breakdown: %s",
        time.time() - t0,
        status_counts,
    )

    # Local TrOCR transcription with benchmark gate
    ocr = LocalTrOCR(model_repo=ocr_cfg["model_repo"], device="cuda")
    bs = ocr_cfg["batch_size"]
    bench_n = min(ocr_cfg["benchmark_lines"], len(all_records))

    tb0 = time.time()
    for start in range(0, bench_n, bs):
        batch = all_records[start : start + bs]
        res = ocr.transcribe_batch([r["image"] for r in batch])
        for r, (txt, conf) in zip(batch, res):
            r["text_ocr"] = txt
            r["ocr_confidence"] = conf
            r["category"] = classify_ocr_sample(
                txt, conf, ocr_cfg["high_conf_threshold"], ocr_cfg["min_english_chars"]
            )
    bench_dt = max(0.01, time.time() - tb0)
    sec_per_line = bench_dt / max(1, bench_n)
    projected_total_sec = sec_per_line * len(all_records)
    logger.info(
        "OCR benchmark: %d lines in %.2fs (%.3fs/line). Projected full OCR on %d lines: %.1fs",
        bench_n,
        bench_dt,
        sec_per_line,
        len(all_records),
        projected_total_sec,
    )

    if projected_total_sec <= ocr_cfg["max_ocr_seconds"]:
        ocr_target_indices = list(range(bench_n, len(all_records)))
        ocr_mode = "full"
    else:
        cap = min(ocr_cfg["sample_cap_if_slow"], len(all_records))
        step = max(1, len(all_records) // cap)
        ocr_target_indices = [i for i in range(0, len(all_records), step) if i >= bench_n][:cap]
        ocr_mode = f"stratified_sample_{len(ocr_target_indices) + bench_n}"
        logger.warning(
            "Full OCR exceeds %.0fs cap; running stratified OCR on %d lines.",
            ocr_cfg["max_ocr_seconds"],
            len(ocr_target_indices) + bench_n,
        )

    for start in range(0, len(ocr_target_indices), bs):
        idxs = ocr_target_indices[start : start + bs]
        res = ocr.transcribe_batch([all_records[i]["image"] for i in idxs])
        for i, (txt, conf) in zip(idxs, res):
            r = all_records[i]
            r["text_ocr"] = txt
            r["ocr_confidence"] = conf
            r["category"] = classify_ocr_sample(
                txt, conf, ocr_cfg["high_conf_threshold"], ocr_cfg["min_english_chars"]
            )

    manifest_path = Path(paths["manifests_dir"]) / "extracted_lines.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r) + "\n")

    cat_counts: Dict[str, int] = {}
    for r in all_records:
        cat_counts[r["category"]] = cat_counts.get(r["category"], 0) + 1

    summary = {
        "total_pages_processed": len(pages),
        "line_status_counts": status_counts,
        "clean_lines_total": len(all_records),
        "ocr_mode": ocr_mode,
        "ocr_projected_full_seconds": round(projected_total_sec, 1),
        "ocr_category_counts": cat_counts,
    }
    summary_path = Path(paths["manifests_dir"]) / "phase2_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Phase 2 summary: %s", summary)

    # Contact sheet prioritizing high-confidence English prose lines + diverse samples
    high_conf_rows = [r for r in all_records if r["category"] == "english_prose_high_conf"]
    review_rows = [r for r in all_records if r["category"] == "needs_review"]
    grid_rows = (high_conf_rows[:: max(1, len(high_conf_rows) // 16)][:16]) + (
        review_rows[:: max(1, len(review_rows) // 8)][:8]
    )
    make_contact_sheet(
        grid_rows,
        Path(paths["outputs_dir"]) / "baseline" / "phase2_extracted_lines_grid.png",
    )


if __name__ == "__main__":
    main()
