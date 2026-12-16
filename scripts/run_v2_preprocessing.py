"""Run Step 2: V2 curved-rule removal and intelligent line segmentation across all 380 canonical pages."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import configure_environment, load_config, set_seed, setup_logging

configure_environment(load_config())

from src.handwriting_extraction.v2_segmenter import extract_v2_lines_from_page


def save_v2_sample_grid(candidates: List[Dict[str, Any]], out_path: Path, max_items: int = 24) -> None:
    """Save a visual grid of v2 de-ruled candidate lines (including split long lines)."""
    split_ones = [c for c in candidates if c.get("was_split")]
    normal_ones = [c for c in candidates if not c.get("was_split")]
    picked = (
        normal_ones[:: max(1, len(normal_ones) // 16)][:16]
        + split_ones[:: max(1, len(split_ones) // 8)][:8]
    )[:max_items]
    if not picked:
        return
    canvas = Image.new("RGB", (1200, 32 + len(picked) * 84), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((8, 6), "V2 De-Ruled Candidate Lines (Top=Standard, Bottom=Word-Gap Split Sub-Lines)", fill="black", font=font)
    for i, r in enumerate(picked):
        y = 30 + i * 84
        im = Image.open(r["image"]).convert("RGB")
        canvas.paste(im.crop((0, 0, min(im.width, 1150), 64)), (8, y + 14))
        draw.text(
            (8, y),
            f"{r['id']} | w64={r['width_h64']} | split={r['was_split']} | comp={r['glyph_components']} | {r['source_pdf']} p{r['page']}",
            fill="navy",
            font=font,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    logger = setup_logging(cfg, "v2_preprocessing")

    paths = cfg["paths"]
    manifests_dir = Path(paths["manifests_dir"])
    pages_manifest = manifests_dir / "pages_manifest.jsonl"
    pages = [json.loads(l) for l in pages_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]

    v2_root = Path(paths["processed_dir"]) / "v2_deruled"
    raw_dir = v2_root / "lines_raw"
    h64_dir = v2_root / "lines_h64"

    all_records: List[Dict[str, Any]] = []
    cat_counts: Dict[str, int] = {}
    total_curves = 0
    split_sublines = 0
    t0 = time.time()

    logger.info("Running v2 curved de-ruling and segmentation across %d canonical pages...", len(pages))
    for idx, p in enumerate(pages, start=1):
        recs, meta = extract_v2_lines_from_page(
            page_img_path=Path(p["page_image"]),
            source_pdf=p["source_pdf"],
            page_num=p["page"],
            raw_out_dir=raw_dir,
            h64_out_dir=h64_dir,
            target_height=cfg["dataset"]["target_line_height"],
            max_h64_w=1150,
            save_rejected=False,
        )
        total_curves += meta["curves_removed"]
        for r in recs:
            cat = r["category"]
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
            if cat == "candidate_line" and r.get("was_split"):
                split_sublines += 1
            all_records.append(r)

        if idx % 50 == 0 or idx == len(pages):
            logger.info(
                "V2 processed %d/%d pages | candidate_line=%d | split_sublines=%d",
                idx,
                len(pages),
                cat_counts.get("candidate_line", 0),
                split_sublines,
            )

    all_manifest = manifests_dir / "v2_lines_all.jsonl"
    with all_manifest.open("w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r) + "\n")

    candidates = [r for r in all_records if r["category"] == "candidate_line"]
    cand_manifest = manifests_dir / "v2_candidate_lines.jsonl"
    with cand_manifest.open("w", encoding="utf-8") as f:
        for r in candidates:
            f.write(json.dumps(r) + "\n")

    widths = [r["width_h64"] for r in candidates]
    summary = {
        "pages_processed": len(pages),
        "elapsed_seconds": round(time.time() - t0, 1),
        "total_curves_removed": total_curves,
        "total_crops_extracted": len(all_records),
        "category_counts": cat_counts,
        "candidate_lines_total": len(candidates),
        "candidate_sublines_from_word_gap_split": split_sublines,
        "candidate_width_h64_min": int(min(widths)) if widths else 0,
        "candidate_width_h64_median": int(np.median(widths)) if widths else 0,
        "candidate_width_h64_p90": int(np.percentile(widths, 90)) if widths else 0,
        "candidate_width_h64_max": int(max(widths)) if widths else 0,
    }
    summary_path = manifests_dir / "v2_preprocessing_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("V2 preprocessing complete: %s", summary)

    save_v2_sample_grid(
        candidates,
        Path(paths["outputs_dir"]) / "comparisons" / "v2_candidate_lines_grid.png",
    )


if __name__ == "__main__":
    main()
