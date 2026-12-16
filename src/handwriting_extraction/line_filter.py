"""Post-extraction usability filter for segmented handwritten line crops."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import cv2
import numpy as np
from PIL import Image


def evaluate_line_usability(
    h64_path: str | Path,
    raw_w: int,
    raw_h: int,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Filter out horizontal divider bars, blank margin strips, and low-glyph noise crops."""
    img = Image.open(h64_path).convert("L")
    arr = np.asarray(img, dtype=np.uint8)
    h64_h, h64_w = arr.shape

    dark = (arr < 190).astype(np.uint8)
    ink_ratio = float(dark.mean())
    ys, _ = np.where(dark > 0)
    vert_span = int(ys.max() - ys.min()) if len(ys) > 0 else 0
    horiz_cov = float((dark.sum(axis=0) > 0).mean())

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    glyph_components = sum(1 for lbl in range(1, num_labels) if int(stats[lbl, cv2.CC_STAT_AREA]) >= 6)

    metrics = {
        "glyph_components": glyph_components,
        "vertical_span_h64": vert_span,
        "horiz_coverage": round(horiz_cov, 3),
        "ink_ratio_h64": round(ink_ratio, 4),
    }

    if raw_h < 34:
        return False, "rejected_thin_divider", metrics
    if h64_w > 1850 or h64_w < 120:
        return False, "rejected_extreme_width", metrics
    if vert_span < 16:
        return False, "rejected_flat_stroke", metrics
    if glyph_components < 5:
        return False, "rejected_too_few_glyphs", metrics
    if horiz_cov < 0.25:
        return False, "rejected_sparse_line", metrics
    if ink_ratio < 0.018 or ink_ratio > 0.36:
        return False, "rejected_ink_density", metrics

    return True, "usable", metrics
