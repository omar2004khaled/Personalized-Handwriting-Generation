"""Read-only inventory, deduplication, and quality audit for raw handwriting PDFs."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from pypdf import PdfReader

logger = logging.getLogger("personalscript.inventory")

WATERMARK_PHRASES = ("camscanner", "scanned with")


def compute_sha256(path: Path) -> str:
    """Compute full SHA-256 hex digest of a file without modifying it."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(pil_img: Image.Image, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash (dHash) of a PIL image."""
    gray = pil_img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(bool(b))
    return bits


def hamming_distance(h1: int, h2: int) -> int:
    """Return Hamming distance between two integer bitmasks."""
    return (h1 ^ h2).bit_count()


def clean_selectable_text(raw_text: str) -> str:
    """Strip CamScanner watermark text to determine if real selectable text exists."""
    txt = (raw_text or "").strip()
    for line in txt.splitlines():
        low = line.strip().lower()
        if any(p in low for p in WATERMARK_PHRASES) and len(low) < 40:
            txt = txt.replace(line, "")
    return txt.strip()


def extract_largest_embedded_image(page: Any) -> Tuple[Optional[Image.Image], List[Tuple[int, int]]]:
    """Return the largest embedded RGB image on a PDF page, skipping tiny watermark logos."""
    best_im: Optional[Image.Image] = None
    best_area = 0
    all_sizes: List[Tuple[int, int]] = []
    for im_obj in page.images:
        try:
            pil_im = im_obj.image
            if pil_im is None:
                continue
            w, h = pil_im.size
            all_sizes.append((w, h))
            # CamScanner embeds a 234x234 logo watermark on every page; skip small square logos
            if w <= 260 and h <= 260:
                continue
            area = w * h
            if area > best_area:
                best_area = area
                best_im = pil_im.convert("RGB")
        except Exception:
            continue
    return best_im, all_sizes


@dataclass
class PdfRecord:
    filename: str
    relative_path: str
    size_bytes: int
    sha256: str
    is_exact_file_dup: bool
    canonical_file: str
    excluded: bool
    exclusion_reason: str
    num_pages: int
    page_dims_pt: List[Tuple[float, float]]
    pages_with_embedded_images: int
    pages_with_real_selectable_text: int
    sample_real_text: str
    min_img_res: Optional[Tuple[int, int]]
    max_img_res: Optional[Tuple[int, int]]
    read_error: str = ""


def build_pdf_inventory(
    raw_pdfs_dir: Path,
    excluded_pdfs: List[str],
    manifests_dir: Path,
    dhash_threshold: int = 4,
) -> Dict[str, Any]:
    """Inspect all PDFs recursively (strictly read-only) and save JSON/CSV manifests."""
    raw_pdfs_dir = Path(raw_pdfs_dir)
    manifests_dir = Path(manifests_dir)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    excluded_set = {name.lower() for name in excluded_pdfs}
    pdf_paths = sorted(raw_pdfs_dir.rglob("*.pdf"))
    logger.info("Scanning %d PDF files in %s (read-only)...", len(pdf_paths), raw_pdfs_dir)

    seen_hashes: Dict[str, str] = {}
    records: List[PdfRecord] = []
    seen_page_dhashes: List[Tuple[int, str, int]] = []  # (dhash, filename, page_num)

    unique_pages_kept: List[Dict[str, Any]] = []
    page_dup_log: List[Dict[str, Any]] = []

    for pdf_path in pdf_paths:
        sha = compute_sha256(pdf_path)
        is_file_dup = sha in seen_hashes
        canonical_file = seen_hashes.get(sha, pdf_path.name)
        if not is_file_dup:
            seen_hashes[sha] = pdf_path.name

        is_excluded = pdf_path.name.lower() in excluded_set
        exclusion_reason = (
            "Excluded non-user / typed solution PDF per audit"
            if is_excluded
            else ("Exact SHA-256 duplicate of " + canonical_file if is_file_dup else "")
        )

        dims_set = set()
        img_pages = 0
        real_txt_pages = 0
        sample_real_txt = ""
        resolutions: List[Tuple[int, int]] = []
        n_pages = 0
        err_msg = ""

        try:
            reader = PdfReader(str(pdf_path))
            n_pages = len(reader.pages)
            for page_idx, page in enumerate(reader.pages, start=1):
                mb = page.mediabox
                dims_set.add((round(float(mb.width), 1), round(float(mb.height), 1)))
                real_txt = clean_selectable_text(page.extract_text() or "")
                if len(real_txt) > 20:
                    real_txt_pages += 1
                    if not sample_real_txt:
                        sample_real_txt = real_txt[:120].replace("\n", " ")

                best_im, _ = extract_largest_embedded_image(page)
                if best_im is not None:
                    img_pages += 1
                    resolutions.append(best_im.size)

                    # Only deduplicate pages across unique, non-excluded PDFs
                    if not is_file_dup and not is_excluded:
                        dh = compute_dhash(best_im)
                        matched = None
                        for prev_dh, prev_file, prev_pg in seen_page_dhashes:
                            dist = hamming_distance(dh, prev_dh)
                            if dist <= dhash_threshold:
                                matched = (prev_file, prev_pg, dist)
                                break
                        if matched is not None:
                            page_dup_log.append(
                                {
                                    "pdf": pdf_path.name,
                                    "page": page_idx,
                                    "duplicate_of_pdf": matched[0],
                                    "duplicate_of_page": matched[1],
                                    "dhash_distance": matched[2],
                                }
                            )
                        else:
                            seen_page_dhashes.append((dh, pdf_path.name, page_idx))
                            unique_pages_kept.append(
                                {
                                    "pdf": pdf_path.name,
                                    "pdf_path": str(pdf_path),
                                    "page": page_idx,
                                    "width": best_im.width,
                                    "height": best_im.height,
                                    "has_real_selectable_text": len(real_txt) > 20,
                                    "dhash": f"{dh:016x}",
                                }
                            )
                elif not is_file_dup and not is_excluded:
                    # Fallback entry for pages without large embedded image
                    unique_pages_kept.append(
                        {
                            "pdf": pdf_path.name,
                            "pdf_path": str(pdf_path),
                            "page": page_idx,
                            "width": None,
                            "height": None,
                            "has_real_selectable_text": len(real_txt) > 20,
                            "dhash": None,
                        }
                    )
        except Exception as exc:
            err_msg = str(exc)
            logger.warning("Failed reading %s: %s", pdf_path.name, exc)

        min_res = min(resolutions, key=lambda x: x[0] * x[1]) if resolutions else None
        max_res = max(resolutions, key=lambda x: x[0] * x[1]) if resolutions else None

        records.append(
            PdfRecord(
                filename=pdf_path.name,
                relative_path=str(pdf_path.relative_to(raw_pdfs_dir)),
                size_bytes=pdf_path.stat().st_size,
                sha256=sha,
                is_exact_file_dup=is_file_dup,
                canonical_file=canonical_file,
                excluded=is_excluded,
                exclusion_reason=exclusion_reason,
                num_pages=n_pages,
                page_dims_pt=sorted(dims_set),
                pages_with_embedded_images=img_pages,
                pages_with_real_selectable_text=real_txt_pages,
                sample_real_text=sample_real_txt,
                min_img_res=min_res,
                max_img_res=max_res,
                read_error=err_msg,
            )
        )

    summary = {
        "total_pdfs": len(records),
        "unique_pdfs_by_sha256": sum(1 for r in records if not r.is_exact_file_dup),
        "exact_duplicate_pdfs": sum(1 for r in records if r.is_exact_file_dup),
        "excluded_pdfs_count": sum(1 for r in records if r.excluded and not r.is_exact_file_dup),
        "active_unique_pdfs": sum(1 for r in records if not r.excluded and not r.is_exact_file_dup),
        "total_pages_all_pdfs": sum(r.num_pages for r in records),
        "total_pages_unique_active_pdfs": sum(
            r.num_pages for r in records if not r.excluded and not r.is_exact_file_dup
        ),
        "exact_or_near_duplicate_pages_removed": len(page_dup_log),
        "unique_authentic_pages_kept": len(unique_pages_kept),
        "read_errors": sum(1 for r in records if r.read_error),
    }

    payload = {
        "summary": summary,
        "pdfs": [asdict(r) for r in records],
        "page_duplicates": page_dup_log,
        "unique_pages": unique_pages_kept,
    }

    json_path = manifests_dir / "pdf_inventory.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    csv_path = manifests_dir / "pdf_inventory.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(records[0]).keys()) if records else [])
        writer.writeheader()
        for r in records:
            writer.writerow(asdict(r))

    logger.info("PDF inventory saved to %s | Summary: %s", json_path, summary)
    return payload
