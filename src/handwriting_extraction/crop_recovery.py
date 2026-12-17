"""Damaged crop recovery by tracing back to canonical source pages and re-segmenting cleanly."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from src.handwriting_extraction.curved_rule_remover import remove_curved_ruled_lines
from src.handwriting_extraction.line_extractor import (
    deskew_image,
    estimate_skew_angle,
    remove_spiral_and_frame_artifacts,
)
from src.handwriting_extraction.orientation import remove_vertical_notebook_borders
from src.handwriting_extraction.v4_cleaner import (
    analyze_line_quality,
    clean_and_whiten_line_v4,
    resize_h64_preserve,
    trim_white_margins_safe,
)

logger = logging.getLogger("personalscript.crop_recovery")

_PAGE_CACHE: Dict[str, np.ndarray] = {}


def _get_cleaned_page(page_img_path: Path) -> Optional[np.ndarray]:
    """Load, deskew, strip vertical borders, and de-rule a canonical page with in-memory LRU cache."""
    key = str(page_img_path)
    if key in _PAGE_CACHE:
        return _PAGE_CACHE[key]
    if not page_img_path.exists():
        return None
    if len(_PAGE_CACHE) > 24:
        _PAGE_CACHE.clear()

    gray = np.asarray(Image.open(page_img_path).convert("L"), dtype=np.uint8)
    no_margins = remove_spiral_and_frame_artifacts(gray)
    no_margins = remove_vertical_notebook_borders(no_margins)
    skew = estimate_skew_angle(no_margins)
    deskewed = deskew_image(no_margins, skew)
    cleaned, _ = remove_curved_ruled_lines(deskewed)
    _PAGE_CACHE[key] = cleaned
    return cleaned


def _locate_raw_band_on_page(page_cleaned: np.ndarray, orig_crop_gray: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Find best matching (y0, y1, x0, x1) band on cleaned source page via multi-scale template matching."""
    ph, pw = page_cleaned.shape
    ch, cw = orig_crop_gray.shape
    if ch < 12 or cw < 24 or ch >= ph or cw >= pw:
        return None

    scale = 0.25
    p_s = cv2.resize(page_cleaned, (max(32, int(pw * scale)), max(32, int(ph * scale))), interpolation=cv2.INTER_AREA)
    c_s = cv2.resize(orig_crop_gray, (max(8, int(cw * scale)), max(8, int(ch * scale))), interpolation=cv2.INTER_AREA)
    if c_s.shape[0] >= p_s.shape[0] or c_s.shape[1] >= p_s.shape[1]:
        return None

    res = cv2.matchTemplate(255 - p_s, 255 - c_s, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if max_val < 0.40:
        return None

    sx, sy = max_loc
    y0 = max(0, int(round(sy / scale)))
    x0 = max(0, int(round(sx / scale)))
    y1 = min(ph, y0 + ch)
    x1 = min(pw, x0 + cw)
    return (y0, y1, x0, x1)


def recover_damaged_crop_from_page(
    rec: Dict[str, Any],
    out_raw_dir: Path,
    out_h64_dir: Path,
    target_height: int = 64,
) -> Dict[str, Any]:
    """Attempt non-destructive recovery of a clipped or border-barred crop.

    Step 1: Apply V4 border stripping + whitening directly on the original raw crop.
    Step 2: If vertical clipping persists or the crop was border-contaminated, trace back to
            the canonical source page, expand vertical/horizontal bounds safely until ink clears
            adjacent boundaries (without merging neighboring lines), re-trim, and compare quality.
    """
    raw_p = Path(rec.get("raw_image") or rec.get("image") or "")
    h64_p = Path(rec.get("image") or "")
    src_path = raw_p if raw_p.exists() else h64_p
    if not src_path.exists():
        return {"recovered": False, "reason": "missing_source_crop"}

    orig_gray = np.asarray(Image.open(src_path).convert("L"), dtype=np.uint8)
    q_before = analyze_line_quality(orig_gray)

    # Candidate A: Direct V4 border strip + rule dash lift + whitening on existing raw crop
    cand_raw, clean_meta = clean_and_whiten_line_v4(orig_gray)
    cand_raw = trim_white_margins_safe(cand_raw, pad_x=10, pad_y=6)
    method = "direct_v4_border_strip_and_whiten"

    q_a = analyze_line_quality(cand_raw)
    page_img_str = rec.get("page_image") or ""
    used_page_reseg = False

    # Candidate B: If vertical clipping or low/partial segmentation persists, trace back to page!
    if (not q_a["is_clean"] or "clipped_vertical" in q_a["quality_flags"]) and page_img_str:
        page_cleaned = _get_cleaned_page(Path(page_img_str))
        if page_cleaned is not None:
            band = _locate_raw_band_on_page(page_cleaned, orig_gray)
            if band is not None:
                y0, y1, x0, x1 = band
                ph, pw = page_cleaned.shape
                # Expand vertical margin up to 18 px only until a white row valley is hit (prevents line merge)
                new_y0 = y0
                for step in range(1, 19):
                    yy = y0 - step
                    if yy <= 0:
                        break
                    row_ink = int((page_cleaned[yy, max(0, x0 - 16) : min(pw, x1 + 16)] < 175).sum())
                    new_y0 = yy
                    if row_ink == 0:
                        break
                new_y1 = y1
                for step in range(0, 19):
                    yy = y1 + step
                    if yy >= ph:
                        break
                    row_ink = int((page_cleaned[yy, max(0, x0 - 16) : min(pw, x1 + 16)] < 175).sum())
                    new_y1 = yy + 1
                    if row_ink == 0:
                        break
                new_x0 = max(0, x0 - 20)
                new_x1 = min(pw, x1 + 20)
                # Guard against expanding into a neighboring merged line (> 1.45x height)
                if (new_y1 - new_y0) <= int(1.45 * orig_gray.shape[0]) + 18:
                    re_crop = page_cleaned[new_y0:new_y1, new_x0:new_x1]
                    re_clean, re_meta = clean_and_whiten_line_v4(re_crop)
                    re_clean = trim_white_margins_safe(re_clean, pad_x=10, pad_y=6)
                    q_b = analyze_line_quality(re_clean)
                    if len(q_b["quality_flags"]) <= len(q_a["quality_flags"]) and q_b["is_clean"]:
                        cand_raw = re_clean
                        clean_meta = re_meta
                        q_a = q_b
                        method = "page_trace_expanded_reseg"
                        used_page_reseg = True

    # Evaluate at h64 (model input scale)
    h64_im = resize_h64_preserve(cand_raw, target_height=target_height)
    q_h64 = analyze_line_quality(np.asarray(h64_im, dtype=np.uint8))

    # Reject recovered output if empty, tiny width, dense blob, or still broken
    if h64_im.width < 120 or h64_im.width > 1250 or not q_h64["is_clean"]:
        return {
            "recovered": False,
            "reason": "still_damaged_after_recovery",
            "method": method,
            "used_page_reseg": used_page_reseg,
            "quality_before": q_before,
            "quality_after": q_h64,
        }

    out_raw_dir.mkdir(parents=True, exist_ok=True)
    out_h64_dir.mkdir(parents=True, exist_ok=True)
    rid = rec["id"]
    out_raw_p = out_raw_dir / f"{rid}.png"
    out_h64_p = out_h64_dir / f"{rid}.png"
    Image.fromarray(cand_raw).save(out_raw_p, format="PNG")
    h64_im.save(out_h64_p, format="PNG")

    return {
        "recovered": True,
        "method": method,
        "used_page_reseg": used_page_reseg,
        "orig_image": str(h64_p if h64_p.exists() else src_path),
        "raw_image": str(out_raw_p),
        "image": str(out_h64_p),
        "width_h64": int(h64_im.width),
        "quality_before": q_before,
        "quality_after": q_h64,
        "clean_meta": clean_meta,
    }
