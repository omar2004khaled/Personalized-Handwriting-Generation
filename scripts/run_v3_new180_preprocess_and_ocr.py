"""Step 2: Run vertical-border cleanup, curved de-ruling, line segmentation, and chunked local OCR on 180 new pages."""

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

from src.handwriting_extraction.curved_rule_remover import remove_curved_ruled_lines
from src.handwriting_extraction.line_extractor import (
    deskew_image,
    estimate_skew_angle,
    remove_spiral_and_frame_artifacts,
)
from src.handwriting_extraction.orientation import remove_vertical_notebook_borders
from src.handwriting_extraction.v2_segmenter import extract_v2_lines_from_page
from src.transcription.chunked_ocr import (
    ChunkedLocalTrOCR,
    compute_dual_ocr_agreement,
    detect_math_or_uncertainty,
)


def make_derule_qa_sheet(sample_paths: List[Path], out_path: Path) -> None:
    """Create side-by-side before/after de-ruling + vertical-border removal QA sheet."""
    if not sample_paths:
        return
    tw, th = 560, 760
    canvas = Image.new("RGB", (2 * tw + 36, len(sample_paths) * (th + 34) + 38), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((12, 10), "V3 New 180 Preprocessing QA: Oriented Input (Left) vs De-Ruled + Border-Stripped (Right)", fill="black", font=font)

    for idx, p in enumerate(sample_paths):
        gray = np.asarray(Image.open(p).convert("L"), dtype=np.uint8)
        cleaned = remove_spiral_and_frame_artifacts(gray)
        cleaned = remove_vertical_notebook_borders(cleaned)
        skew = estimate_skew_angle(cleaned)
        cleaned = deskew_image(cleaned, skew)
        deruled, info = remove_curved_ruled_lines(cleaned)

        left_im = Image.open(p).convert("RGB")
        right_im = Image.fromarray(deruled).convert("RGB")
        left_im.thumbnail((tw, th), Image.Resampling.LANCZOS)
        right_im.thumbnail((tw, th), Image.Resampling.LANCZOS)

        y0 = 36 + idx * (th + 34)
        draw.text((12, y0), f"{p.name} | skew={skew:.2f}deg | curves={info['curves_detected']}", fill="navy", font=font)
        canvas.paste(left_im, (12, y0 + 16))
        canvas.paste(right_im, (tw + 24, y0 + 16))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    cfg = load_config()
    logger = setup_logging(cfg, "v3_new180_preprocess_ocr")
    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    inv_path = manifests_dir / "v3_new180_inventory.json"
    inv = json.loads(inv_path.read_text(encoding="utf-8"))

    v3_dir = Path(cfg["paths"]["processed_dir"]) / "v3_new180"
    raw_out = v3_dir / "lines_raw"
    h64_out = v3_dir / "lines_h64"
    raw_out.mkdir(parents=True, exist_ok=True)
    h64_out.mkdir(parents=True, exist_ok=True)

    unique_pages = [item for item in inv["items"] if not item["is_duplicate"]]
    logger.info("Processing %d canonical unique pages from E:\\pdfs\\new...", len(unique_pages))

    # Render QA collage on 6 representative pages (including rotated + bordered sheets)
    qa_pick_names = {"new_019.png", "new_045.png", "new_066.png", "new_090.png", "new_135.png", "new_180.png"}
    qa_paths = [Path(it["oriented_path"]) for it in unique_pages if Path(it["oriented_path"]).name in qa_pick_names]
    if len(qa_paths) < 4:
        qa_paths = [Path(it["oriented_path"]) for it in unique_pages[:6]]
    qa_path = Path(cfg["paths"]["outputs_dir"]) / "comparisons" / "v3_new180_derule_qa.png"
    make_derule_qa_sheet(qa_paths, qa_path)
    logger.info("Saved de-ruling QA sheet to %s", qa_path)

    all_records: List[Dict[str, Any]] = []
    cat_counts: Dict[str, int] = {}
    t0 = time.time()

    for idx, item in enumerate(unique_pages, start=1):
        p_path = Path(item["oriented_path"])
        recs, _ = extract_v2_lines_from_page(
            page_img_path=p_path,
            source_pdf=item["source_pdf"],
            page_num=int(item["page"]),
            raw_out_dir=raw_out,
            h64_out_dir=h64_out,
            target_height=64,
            max_h64_w=1150,
            save_rejected=False,
            strip_vertical_borders=True,
        )
        for r in recs:
            r["id"] = f"v3_{r['id']}"
            r["source_image"] = item["source_image"]
            cat = r["category"]
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
        all_records.extend(recs)
        if idx % 30 == 0 or idx == len(unique_pages):
            logger.info("Segmented %d/%d pages | total_crops=%d", idx, len(unique_pages), len(all_records))

    all_path = manifests_dir / "v3_new180_lines_all.jsonl"
    all_path.write_text("\n".join(json.dumps(r) for r in all_records) + "\n", encoding="utf-8")

    candidates = [r for r in all_records if r["category"] == "candidate_line"]
    cand_path = manifests_dir / "v3_new180_candidates.jsonl"
    cand_path.write_text("\n".join(json.dumps(r) for r in candidates) + "\n", encoding="utf-8")
    logger.info(
        "Segmentation complete in %.1fs: %d total crops -> %d clean candidate_line crops | breakdown=%s",
        time.time() - t0,
        len(all_records),
        len(candidates),
        cat_counts,
    )

    # Chunked local OCR pass 1: TrOCR-large on all candidate lines
    t_ocr = time.time()
    ocr_large = ChunkedLocalTrOCR("microsoft/trocr-large-handwritten", device="cuda")
    img_paths = [c["image"] for c in candidates]
    large_res = ocr_large.transcribe_lines(img_paths, chunk_batch_size=16)
    ocr_large.unload()

    # Pass 2: TrOCR-base dual cross-check on non-hallucination lines with >= 8 alpha chars
    base_indices: List[int] = []
    base_paths: List[str] = []
    for i, (cand, lres) in enumerate(zip(candidates, large_res)):
        chk = detect_math_or_uncertainty(lres["text"], lres["conf_mean"], lres["conf_min"])
        if not chk["is_hallucination"] and sum(ch.isalpha() for ch in chk["cleaned_text"]) >= 8:
            base_indices.append(i)
            base_paths.append(cand["image"])

    base_map: Dict[int, str] = {}
    if base_paths:
        ocr_base = ChunkedLocalTrOCR("microsoft/trocr-base-handwritten", device="cuda")
        base_res = ocr_base.transcribe_lines(base_paths, chunk_batch_size=24)
        ocr_base.unload()
        for idx_pos, bres in zip(base_indices, base_res):
            base_map[idx_pos] = bres["text"]

    ocr_records: List[Dict[str, Any]] = []
    bucket_counts: Dict[str, int] = {}
    confs: List[float] = []
    for i, (cand, lres) in enumerate(zip(candidates, large_res)):
        txt_b = base_map.get(i)
        agree = compute_dual_ocr_agreement(lres["text"], txt_b) if txt_b is not None else None
        chk = detect_math_or_uncertainty(lres["text"], lres["conf_mean"], lres["conf_min"], agree)
        rec = {
            **cand,
            "text_ocr": chk["cleaned_text"],
            "text_ocr_base": txt_b,
            "ocr_confidence": lres["conf_mean"],
            "ocr_conf_min": lres["conf_min"],
            "ocr_chunks": lres["num_chunks"],
            "dual_ocr_agreement": agree,
            "is_equation": chk["is_equation"],
            "is_hallucination": chk["is_hallucination"],
            "is_uncertain": chk["is_uncertain"],
            "ocr_bucket": chk["ocr_bucket"],
        }
        bucket_counts[chk["ocr_bucket"]] = bucket_counts.get(chk["ocr_bucket"], 0) + 1
        confs.append(lres["conf_mean"])
        ocr_records.append(rec)

    ocr_path = manifests_dir / "v3_new180_ocr.jsonl"
    ocr_path.write_text("\n".join(json.dumps(r) for r in ocr_records) + "\n", encoding="utf-8")

    summary = {
        "unique_pages_processed": len(unique_pages),
        "total_crops_extracted": len(all_records),
        "candidate_lines_total": len(candidates),
        "candidate_sublines_from_word_gap_split": sum(1 for r in candidates if r.get("was_split")),
        "category_counts": cat_counts,
        "ocr_processed": len(ocr_records),
        "dual_ocr_crosschecked": len(base_map),
        "equation_flagged_count": sum(1 for r in ocr_records if r["is_equation"]),
        "hallucination_flagged_count": sum(1 for r in ocr_records if r["is_hallucination"]),
        "bucket_counts": bucket_counts,
        "ocr_conf_p10_p50_p90": [
            round(float(np.percentile(confs, 10)), 4) if confs else 0.0,
            round(float(np.percentile(confs, 50)), 4) if confs else 0.0,
            round(float(np.percentile(confs, 90)), 4) if confs else 0.0,
        ],
        "ocr_elapsed_seconds": round(time.time() - t_ocr, 1),
        "derule_qa_image": str(qa_path),
    }
    (manifests_dir / "v3_new180_ocr_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("V3 new180 preprocessing + OCR summary: %s", summary)


if __name__ == "__main__":
    main()
