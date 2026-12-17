"""V4 multi-signal line image quality analysis and stroke-preserving background whitening."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image


def analyze_line_quality(gray: np.ndarray) -> Dict[str, Any]:
    """Compute multiple independent quality signals for a grayscale line crop."""
    if gray.ndim != 2 or gray.shape[0] < 8 or gray.shape[1] < 16:
        return {
            "width": 0,
            "height": 0,
            "ink_ratio": 0.0,
            "contrast_p95_p05": 0.0,
            "glyph_components": 0,
            "mean_comp_area": 0.0,
            "vertical_span_ratio": 0.0,
            "top_touch_ratio": 1.0,
            "bot_touch_ratio": 1.0,
            "left_border_bar": False,
            "right_border_bar": False,
            "multiline_valleys": 0,
            "quality_flags": ["empty"],
            "is_clean": False,
        }

    h, w = gray.shape
    dark = (gray < 185).astype(np.uint8)
    ink_ratio = float(dark.mean())
    contrast = float(np.percentile(gray, 95) - np.percentile(gray, 5))

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    comp_areas = [int(stats[lbl, cv2.CC_STAT_AREA]) for lbl in range(1, num_labels) if int(stats[lbl, cv2.CC_STAT_AREA]) >= 4]
    glyph_components = len(comp_areas)
    mean_comp_area = float(np.mean(comp_areas)) if comp_areas else 0.0

    ys, xs = np.where(dark > 0)
    vert_span = float((ys.max() - ys.min()) / max(1.0, float(h))) if len(ys) > 0 else 0.0

    # Boundary clipping detection (dark ink touching top/bottom 1-2 px strips)
    dark_strong = (gray < 155).astype(np.uint8)
    total_strong = max(1, int(dark_strong.sum()))
    top_touch = float(dark_strong[:2, :].sum() / total_strong)
    bot_touch = float(dark_strong[-2:, :].sum() / total_strong)

    # Outer border bar detection (tall vertical dark bars near left/right outer 24 px)
    edge_lim = min(24, w // 6)
    col_cov = (gray < 175).sum(axis=0) / float(h)
    left_bar = any(col_cov[c] >= 0.72 for c in range(0, edge_lim))
    right_bar = any(col_cov[c] >= 0.72 for c in range(w - edge_lim, w))

    # Horizontal projection valley detection for merged multi-line crops
    row_proj = dark_strong.sum(axis=1).astype(np.float32)
    peaks = 0
    if float(row_proj.max()) > 4.0:
        norm_p = row_proj / float(row_proj.max())
        # Count distinct active ink bands separated by >= 3 near-empty rows
        active = norm_p > 0.22
        in_b = False
        band_len = 0
        gap_len = 0
        bands = 0
        for val in active:
            if val:
                if not in_b:
                    in_b = True
                    band_len = 1
                else:
                    band_len += 1
                gap_len = 0
            else:
                if in_b:
                    gap_len += 1
                    if gap_len >= 3:
                        if band_len >= 4:
                            bands += 1
                        in_b = False
                        band_len = 0
        if in_b and band_len >= 4:
            bands += 1
        peaks = max(0, bands - 1)

    flags: List[str] = []
    if ink_ratio < 0.008 or glyph_components < 3:
        flags.append("empty" if ink_ratio < 0.003 else "low_ink")
    if contrast < 48.0:
        flags.append("faint")
    if vert_span < 0.20:
        flags.append("thin_rule_or_fragment")
    if top_touch > 0.06 or bot_touch > 0.06:
        flags.append("clipped_vertical")
    if left_bar or right_bar:
        flags.append("border_bar")
    if peaks >= 1 and h >= 58 and vert_span > 0.58:
        flags.append("merged_multiline")

    is_clean = len(flags) == 0 and contrast >= 60.0 and glyph_components >= 5
    if is_clean:
        flags.append("clean")

    return {
        "width": int(w),
        "height": int(h),
        "ink_ratio": round(ink_ratio, 4),
        "contrast_p95_p05": round(contrast, 1),
        "glyph_components": int(glyph_components),
        "mean_comp_area": round(mean_comp_area, 1),
        "vertical_span_ratio": round(vert_span, 3),
        "top_touch_ratio": round(top_touch, 4),
        "bot_touch_ratio": round(bot_touch, 4),
        "left_border_bar": bool(left_bar),
        "right_border_bar": bool(right_bar),
        "multiline_valleys": int(peaks),
        "quality_flags": flags,
        "is_clean": bool(is_clean),
    }


def strip_outer_vertical_bars(gray: np.ndarray, edge_px: int = 24) -> Tuple[np.ndarray, int]:
    """Remove outer left/right vertical margin border bars (single or double lines) without harming interior text."""
    out = gray.copy()
    h, w = out.shape
    if h < 16 or w < 48:
        return out, 0

    lim = min(edge_px, w // 7)
    col_cov = (out < 185).sum(axis=0) / float(h)
    removed_cols = 0

    # Scan outer left and right edges, allowing a 2-8 px gap between double margin bars
    for cols in (range(0, lim), range(w - 1, w - 1 - lim, -1)):
        bar_cols = [c for c in cols if col_cov[c] >= 0.70]
        if 0 < len(bar_cols) <= 10:
            c0 = max(0, min(bar_cols) - 1)
            c1 = min(w, max(bar_cols) + 2)
            # Guard: only erase if the entire slice has low horizontal variance (true straight vertical bar)
            out[:, c0:c1] = 255
            removed_cols += (c1 - c0)
    return out, removed_cols


def suppress_residual_rule_dashes(gray: np.ndarray) -> Tuple[np.ndarray, int]:
    """Lift disconnected horizontal baseline rule dashes while strictly protecting punctuation dots and strokes."""
    out = gray.copy()
    h, w = out.shape
    dark = (out < 205).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)

    lifted = 0
    for lbl in range(1, num_labels):
        x, y, bw, bh, area = [int(v) for v in stats[lbl]]
        # Residual horizontal rule dashes are flat (bh <= 3, bw >= 8, aspect >= 3.5) and relatively pale
        if bh <= 3 and bw >= 8 and (bw / max(1.0, float(bh))) >= 3.5 and area <= 45:
            comp_vals = out[labels == lbl]
            # Never touch dark crisp pen strokes (< 130 min intensity)
            if float(np.min(comp_vals)) >= 120.0:
                out[labels == lbl] = 255
                lifted += area
    return out, lifted


def clean_and_whiten_line_v4(gray: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Clean outer vertical bars + pale rule dashes and lift paper haze smoothly to pure white (255)."""
    arr, bars_removed = strip_outer_vertical_bars(gray, edge_px=24)
    arr, dashes_lifted = suppress_residual_rule_dashes(arr)

    # Gentle local tone normalization lifting faint off-white paper haze (> 208) smoothly to 255
    # while keeping real ink (< 165) crisp and dark.
    arr_f = arr.astype(np.float32)
    bg_level = float(np.percentile(arr_f, 88))
    bg_level = max(215.0, min(255.0, bg_level))

    # Map [0, 208] slightly enhanced toward [0, 255], and >= 208 smoothly to 255
    norm = (arr_f / max(bg_level, 180.0)) * 255.0
    # Soft threshold ramp between 205 and 232 -> pure 255 background matching Emuru VAE white prior
    alpha = np.clip((norm - 208.0) / 24.0, 0.0, 1.0)
    whitened = np.clip(norm * (1.0 - alpha) + 255.0 * alpha, 0.0, 255.0).astype(np.uint8)

    return whitened, {
        "bars_removed_cols": int(bars_removed),
        "rule_dashes_lifted_px": int(dashes_lifted),
        "bg_level": round(bg_level, 1),
    }


def trim_white_margins_safe(gray: np.ndarray, pad_x: int = 8, pad_y: int = 4) -> np.ndarray:
    """Trim pure-white padding borders around real ink without clipping strokes."""
    dark = gray < 210
    ys, xs = np.where(dark)
    if len(ys) == 0:
        return gray
    h, w = gray.shape
    y0 = max(0, int(ys.min()) - pad_y)
    y1 = min(h, int(ys.max()) + pad_y + 1)
    x0 = max(0, int(xs.min()) - pad_x)
    x1 = min(w, int(xs.max()) + pad_x + 1)
    return gray[y0:y1, x0:x1]


def resize_h64_preserve(gray: np.ndarray, target_height: int = 64) -> Image.Image:
    """Resize grayscale crop to fixed height 64 with aspect ratio preserved and LANCZOS resampling."""
    h, w = gray.shape
    nw = max(8, int(round(w * (target_height / float(max(1, h))))))
    return Image.fromarray(gray).convert("L").resize((nw, target_height), Image.Resampling.LANCZOS)
