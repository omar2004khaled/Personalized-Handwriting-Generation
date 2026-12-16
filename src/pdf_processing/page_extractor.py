"""Extract canonical, deduplicated page images from raw PDFs with quality metrics."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import fitz  # PyMuPDF
import numpy as np
from PIL import Image
from pypdf import PdfReader

from src.pdf_processing.inventory import extract_largest_embedded_image

logger = logging.getLogger("personalscript.page_extractor")


def compute_image_quality_metrics(rgb_img: Image.Image) -> Dict[str, float]:
    """Compute sharpness (Laplacian variance), background brightness, and ink contrast."""
    arr = np.asarray(rgb_img.convert("L"), dtype=np.uint8)
    # Downsample slightly for fast consistent Laplacian sharpness
    h, w = arr.shape
    scale = min(1.0, 1600.0 / max(h, w))
    if scale < 1.0:
        small = cv2.resize(arr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        small = arr
    lap_var = float(cv2.Laplacian(small, cv2.CV_64F).var())
    p5 = float(np.percentile(small, 5))
    p95 = float(np.percentile(small, 95))
    bg_median = float(np.median(small))
    return {
        "laplacian_sharpness": round(lap_var, 2),
        "bg_median_luma": round(bg_median, 2),
        "ink_p5_luma": round(p5, 2),
        "paper_p95_luma": round(p95, 2),
        "contrast_p95_minus_p5": round(p95 - p5, 2),
    }


def _render_page_via_fitz(pdf_path: Path, page_num_1idx: int, dpi: int = 300) -> Image.Image:
    doc = fitz.open(str(pdf_path))
    try:
        page = doc[page_num_1idx - 1]
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    finally:
        doc.close()


def _safe_stem(filename: str) -> str:
    stem = Path(filename).stem
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)


def extract_canonical_pages(
    inventory: Dict[str, Any],
    rendered_pages_dir: Path,
    manifests_dir: Path,
    sample_out_dir: Optional[Path] = None,
    max_pages: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Extract and save each unique non-excluded page as PNG and log pages_manifest.jsonl."""
    rendered_pages_dir = Path(rendered_pages_dir)
    rendered_pages_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir = Path(manifests_dir)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    unique_pages = inventory["unique_pages"]
    if max_pages is not None:
        unique_pages = unique_pages[:max_pages]

    # Group by PDF path so each PDF is opened only once
    by_pdf: Dict[str, List[Dict[str, Any]]] = {}
    for entry in unique_pages:
        by_pdf.setdefault(entry["pdf_path"], []).append(entry)

    manifest_rows: List[Dict[str, Any]] = []
    for pdf_path_str, entries in by_pdf.items():
        pdf_path = Path(pdf_path_str)
        reader = PdfReader(str(pdf_path))
        stem = _safe_stem(pdf_path.name)
        for entry in entries:
            page_num = entry["page"]
            out_name = f"{stem}_p{page_num:03d}.png"
            out_path = rendered_pages_dir / out_name

            if out_path.exists():
                pil_img = Image.open(out_path).convert("RGB")
                source_mode = "cached"
            else:
                pg = reader.pages[page_num - 1]
                pil_img, _ = extract_largest_embedded_image(pg)
                if pil_img is None:
                    pil_img = _render_page_via_fitz(pdf_path, page_num, dpi=300)
                    source_mode = "fitz_300dpi"
                else:
                    source_mode = "embedded_scan"
                pil_img.save(out_path, format="PNG", compress_level=4)

            metrics = compute_image_quality_metrics(pil_img)
            row = {
                "page_image": str(out_path),
                "source_pdf": pdf_path.name,
                "page": page_num,
                "width": pil_img.width,
                "height": pil_img.height,
                "orientation": "landscape" if pil_img.width > pil_img.height else "portrait",
                "extraction_mode": source_mode,
                "dhash": entry.get("dhash"),
                **metrics,
            }
            manifest_rows.append(row)

    manifest_path = manifests_dir / "pages_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for row in manifest_rows:
            f.write(json.dumps(row) + "\n")

    if sample_out_dir is not None and manifest_rows:
        sample_out_dir = Path(sample_out_dir)
        sample_out_dir.mkdir(parents=True, exist_ok=True)
        step = max(1, len(manifest_rows) // 6)
        picked = manifest_rows[::step][:6]
        for row in picked:
            src = Path(row["page_image"])
            shutil.copy2(src, sample_out_dir / src.name)

    logger.info("Extracted %d canonical pages to %s", len(manifest_rows), rendered_pages_dir)
    return manifest_rows
