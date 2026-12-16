"""Run Phase 1: Read-only PDF inventory, deduplication, canonical page extraction, and audit doc."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import configure_environment, load_config, set_seed, setup_logging
from src.pdf_processing.inventory import build_pdf_inventory
from src.pdf_processing.page_extractor import extract_canonical_pages


def write_phase1_report(
    inventory: dict,
    pages: list,
    report_path: Path,
) -> None:
    s = inventory["summary"]
    widths = [p["width"] for p in pages]
    heights = [p["height"] for p in pages]
    sharp = [p["laplacian_sharpness"] for p in pages]
    contrast = [p["contrast_p95_minus_p5"] for p in pages]
    landscape_cnt = sum(1 for p in pages if p["orientation"] == "landscape")
    low_res_cnt = sum(1 for p in pages if p["width"] < 1400 or p["height"] < 1800)
    low_contrast_cnt = sum(1 for p in pages if p["contrast_p95_minus_p5"] < 80)

    dup_groups_lines = []
    seen_canon = {}
    for r in inventory["pdfs"]:
        if r["is_exact_file_dup"]:
            seen_canon.setdefault(r["canonical_file"], []).append(r["filename"])

    for canon, dups in sorted(seen_canon.items()):
        dup_groups_lines.append(f"- `{canon}` == {', '.join(f'`{d}`' for d in dups)}")

    excl_lines = [
        f"- `{r['filename']}` ({r['num_pages']} pages, {r['exclusion_reason']})"
        for r in inventory["pdfs"]
        if r["excluded"] and not r["is_exact_file_dup"]
    ]

    md = f"""# Phase 1 — Dataset Inventory & Quality Audit

## 1. Inventory Summary (`E:\\pdfs` — Unmodified)
| Metric | Count |
| :--- | ---: |
| Total PDF files scanned | {s['total_pdfs']} |
| Unique PDFs (by SHA-256) | {s['unique_pdfs_by_sha256']} |
| Exact duplicate PDF files | {s['exact_duplicate_pdfs']} |
| Excluded non-user / typed solution PDFs | {s['excluded_pdfs_count']} |
| Active unique writer PDFs | {s['active_unique_pdfs']} |
| Total pages across all 106 PDFs | {s['total_pages_all_pdfs']} |
| Total pages across active unique PDFs | {s['total_pages_unique_active_pdfs']} |
| Exact / near-duplicate pages removed across PDFs (dHash <= 4) | {s['exact_or_near_duplicate_pages_removed']} |
| **Canonical unique authentic handwritten pages extracted** | **{s['unique_authentic_pages_kept']}** |
| PDF read errors | {s['read_errors']} |

## 2. Selectable Text vs. Scanned Handwriting
- Virtually all authentic CamScanner PDFs embed only a single `"CamScanner"` watermark string as selectable text and store each page as a full-resolution scanned RGB image plus a `234×234` CamScanner logo image (filtered out during extraction).
- Only 3 files contained real selectable text/solution formatting:
  - `22010962_Sheet_02.pdf`: 1 URL string on page 1; remaining pages are authentic handwritten notes (kept).
  - Excluded non-user files:
{chr(10).join(excl_lines)}

## 3. Exact Duplicate PDFs Removed
{chr(10).join(dup_groups_lines)}

## 4. Extracted Page Resolution & Image Quality Distribution ({len(pages)} Pages)
- **Width (px):** min `{min(widths)}`, median `{int(np.median(widths))}`, max `{max(widths)}`
- **Height (px):** min `{min(heights)}`, median `{int(np.median(heights))}`, max `{max(heights)}`
- **Laplacian Sharpness:** min `{min(sharp):.1f}`, median `{np.median(sharp):.1f}`, max `{max(sharp):.1f}`
- **Ink-to-Paper Contrast (P95 - P5 luma):** min `{min(contrast):.1f}`, median `{np.median(contrast):.1f}`, max `{max(contrast):.1f}`
- **Landscape pages (`width > height`):** {landscape_cnt}
- **Lower-resolution pages (`w < 1400` or `h < 1800`):** {low_res_cnt}
- **Lower-contrast / washed-out pages (`contrast < 80`):** {low_contrast_cnt}

## 5. Observed Writing & Scan Characteristics (Visual Audit)
1. **Single Consistent Writer:** Header on page 1 shows student ID `22010962` and Arabic signature `عمر خالد حسين`. Body content is predominantly English coursework (NLP, Computer Vision, Compilers, Control Systems, Computer Architecture, Machine Learning) with math derivations, matrices, and diagrams.
2. **Notebook & Scan Artifacts Requiring Careful Preprocessing:**
   - Left-edge spiral notebook binding rings/holes (`~0–10%` width) and printed rounded rectangular page borders.
   - Dark gray/blue horizontal **ruled notebook lines** across every page.
   - Occasional top header band (student ID + Arabic name) above the main ruled region.
   - Some CamScanner B&W/high-contrast scans exhibit slight stroke breakup or uneven shadow along the binding edge.
3. **Recommended Preprocessing Strategy:**
   - Trim spiral binding & outer frame margins automatically.
   - Gentle skew correction (`[-5°, +5°]`) from horizontal rules.
   - **Stroke-preserving ruled-line attenuation** (protecting vertical ink strokes so letter crossbars `t, e, f, z` and baselines are never eroded).
   - Line-level segmentation + aspect-ratio-preserving height-64 normalization (`h64`), filtering out pure 2D math blocks/diagrams so the text-line generator learns clean English handwriting lines without geometric distortion.
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(md, encoding="utf-8")


def main() -> None:
    cfg = load_config()
    configure_environment(cfg)
    set_seed(cfg["seed"])
    logger = setup_logging(cfg, "phase1_audit")

    paths = cfg["paths"]
    ds = cfg["dataset"]

    inventory = build_pdf_inventory(
        raw_pdfs_dir=Path(paths["raw_pdfs_dir"]),
        excluded_pdfs=ds["excluded_pdfs"],
        manifests_dir=Path(paths["manifests_dir"]),
        dhash_threshold=ds["dhash_near_dup_threshold"],
    )

    pages = extract_canonical_pages(
        inventory=inventory,
        rendered_pages_dir=Path(paths["rendered_pages_dir"]),
        manifests_dir=Path(paths["manifests_dir"]),
        sample_out_dir=Path(paths["outputs_dir"]) / "baseline" / "phase1_sample_pages",
    )

    report_path = Path(paths["project_root"]) / "docs" / "PHASE1_DATASET_AUDIT.md"
    write_phase1_report(inventory, pages, report_path)
    logger.info("Phase 1 audit complete. Report written to %s", report_path)


if __name__ == "__main__":
    main()
