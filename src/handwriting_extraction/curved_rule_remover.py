"""Curved and straight horizontal notebook rule detection and stroke-preserving removal."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.handwriting_extraction.line_extractor import flatten_paper_background


def _find_1d_peaks(signal: np.ndarray, min_val: float, min_dist: int) -> List[int]:
    """Find local maxima in a 1D array separated by at least min_dist."""
    n = len(signal)
    candidates: List[Tuple[float, int]] = []
    for i in range(1, n - 1):
        if signal[i] >= min_val and signal[i] >= signal[i - 1] and signal[i] >= signal[i + 1]:
            candidates.append((float(signal[i]), i))
    candidates.sort(reverse=True)
    selected: List[int] = []
    for _, idx in candidates:
        if all(abs(idx - s) >= min_dist for s in selected):
            selected.append(idx)
    selected.sort()
    return selected


def detect_ruled_curves(
    gray_norm: np.ndarray,
    num_slices: int = 24,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Track straight and curved horizontal notebook rules across vertical strips.

    Returns (list of y(x) float curves of length w, thin_horiz darkness map).
    """
    h, w = gray_norm.shape
    dark = np.clip(255.0 - gray_norm.astype(np.float32), 0.0, 255.0).astype(np.uint8)

    # Remove taller vertical pen strokes so thin horizontal rules stand out clearly
    k_h = max(7, int(round(11 * (h / 3200.0))))
    vert_open = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((k_h, 1), np.uint8))
    thin_horiz = cv2.subtract(dark, vert_open)

    # Dilate vertically by 3 px to align local tilt within narrow slices
    thin_dil = cv2.dilate(thin_horiz, np.ones((3, 1), np.uint8))

    slice_centers = np.linspace(0, w - 1, num_slices + 2)[1:-1]
    half_sw = max(24, int(round(0.75 * (w / num_slices))))
    min_peak_dist = max(20, int(round(0.012 * h)))

    slice_peaks: List[Tuple[float, List[int]]] = []
    for xc in slice_centers:
        x0 = max(0, int(round(xc - half_sw)))
        x1 = min(w, int(round(xc + half_sw)))
        strip = thin_dil[:, x0:x1]
        # 35th percentile across strip columns suppresses sparse text while keeping continuous rules
        prof = np.percentile(strip, 35, axis=1).astype(np.float32)
        prof = cv2.GaussianBlur(prof.reshape(-1, 1), (1, 3), 0).flatten()
        thresh = max(7.0, 0.25 * float(np.percentile(prof, 98)))
        peaks = _find_1d_peaks(prof, min_val=thresh, min_dist=min_peak_dist)
        slice_peaks.append((float(xc), peaks))

    # Link peaks across adjacent slices into smooth rule chains
    max_dy = max(6.0, 0.004 * h)
    chains: List[Dict[str, Any]] = []  # {'last_s': int, 'last_y': float, 'pts': [(x, y)]}
    for s_idx, (xc, peaks) in enumerate(slice_peaks):
        used_chains = set()
        for py in peaks:
            best_c = -1
            best_dist = max_dy + 1.0
            for c_idx, ch in enumerate(chains):
                if c_idx in used_chains:
                    continue
                ds = s_idx - ch["last_s"]
                if 1 <= ds <= 2:
                    dist = abs(py - ch["last_y"])
                    if dist <= max_dy * ds and dist < best_dist:
                        best_dist = dist
                        best_c = c_idx
            if best_c >= 0:
                chains[best_c]["last_s"] = s_idx
                chains[best_c]["last_y"] = float(py)
                chains[best_c]["pts"].append((xc, float(py)))
                used_chains.add(best_c)
            else:
                chains.append({"last_s": s_idx, "last_y": float(py), "pts": [(xc, float(py))]})

    min_slices_required = max(6, int(round(0.35 * num_slices)))
    xs_full = np.arange(w, dtype=np.float32)
    curves: List[np.ndarray] = []
    for ch in chains:
        if len(ch["pts"]) < min_slices_required:
            continue
        px = np.array([p[0] for p in ch["pts"]], dtype=np.float32)
        py = np.array([p[1] for p in ch["pts"]], dtype=np.float32)
        # Smooth piecewise linear interpolation with linear edge extrapolation clamped inside [0, h-1]
        y_interp = np.interp(xs_full, px, py)
        if px[0] > 0 and len(px) >= 2:
            slope_l = (py[1] - py[0]) / max(1.0, px[1] - px[0])
            left_mask = xs_full < px[0]
            y_interp[left_mask] = py[0] + slope_l * (xs_full[left_mask] - px[0])
        if px[-1] < w - 1 and len(px) >= 2:
            slope_r = (py[-1] - py[-2]) / max(1.0, px[-1] - px[-2])
            right_mask = xs_full > px[-1]
            y_interp[right_mask] = py[-1] + slope_r * (xs_full[right_mask] - px[-1])
        curves.append(np.clip(y_interp, 0.0, float(h - 1)))

    return curves, thin_horiz


def remove_curved_ruled_lines(gray: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Remove straight and curved horizontal ruling while protecting handwriting strokes and dots."""
    gray_norm = flatten_paper_background(gray)
    h, w = gray_norm.shape
    dark = np.clip(255.0 - gray_norm.astype(np.float32), 0.0, 255.0).astype(np.uint8)

    curves, thin_horiz = detect_ruled_curves(gray_norm)
    if not curves:
        return gray_norm, {"curves_detected": 0, "pixels_cleaned": 0}

    cleaned = gray_norm.copy()
    r = max(2, int(round(3 * (h / 3200.0))))
    snap_rad = max(3, int(round(5 * (h / 3200.0))))
    ctx_gap = r + 1
    ctx_span = 2
    pixels_cleaned = 0

    xs = np.arange(w, dtype=np.int32)
    snap_offs = np.arange(-snap_rad, snap_rad + 1, dtype=np.int32)[:, None]
    above_offs = (-ctx_gap - np.arange(1, ctx_span + 1, dtype=np.int32))[:, None]
    below_offs = (ctx_gap + np.arange(ctx_span, dtype=np.int32))[:, None]
    band_offs = np.arange(-r, r + 1, dtype=np.int32)[:, None]
    alphas = np.linspace(0.0, 1.0, len(band_offs), dtype=np.float32)[:, None]

    for y_curve in curves:
        # Vectorized column-wise ridge tracking within +/- snap_rad
        y_centers = np.rint(y_curve).astype(np.int32)
        y_snap = np.clip(y_centers[None, :] + snap_offs, 0, h - 1)
        snap_vals = thin_horiz[y_snap, xs[None, :]]
        best_idx = np.argmax(snap_vals, axis=0)
        ridge_vals = snap_vals[best_idx, xs].astype(np.float32)
        has_ridge = ridge_vals > 3.5
        y_centers = np.where(has_ridge, y_snap[best_idx, xs], y_centers)

        active_vals = ridge_vals[has_ridge]
        if len(active_vals) < int(0.15 * w):
            continue
        local_rule_dark = float(np.median(active_vals))

        # Vectorized stroke protection check
        y_above = np.clip(y_centers[None, :] + above_offs, 0, h - 1)
        y_below = np.clip(y_centers[None, :] + below_offs, 0, h - 1)
        y_band = np.clip(y_centers[None, :] + band_offs, 0, h - 1)

        above_max = dark[y_above, xs[None, :]].max(axis=0)
        below_max = dark[y_below, xs[None, :]].max(axis=0)
        band_max = dark[y_band, xs[None, :]].max(axis=0)

        border_mask = (y_centers < ctx_gap + ctx_span) | (y_centers >= h - (ctx_gap + ctx_span))
        protected = border_mask | (above_max > 38) | (below_max > 38) | (band_max > (local_rule_dark + 42.0))
        protected = cv2.dilate(protected.astype(np.uint8).reshape(1, -1), np.ones((1, 3), np.uint8)).flatten() > 0

        clean_cols = (~protected) & has_ridge
        if not np.any(clean_cols):
            continue

        cx = xs[clean_cols]
        top_val = np.median(gray_norm[y_above[:, clean_cols], cx[None, :]], axis=0).astype(np.float32)
        bot_val = np.median(gray_norm[y_below[:, clean_cols], cx[None, :]], axis=0).astype(np.float32)
        interp_vals = np.clip(
            np.rint((1.0 - alphas) * top_val[None, :] + alphas * bot_val[None, :]),
            0.0,
            255.0,
        ).astype(np.uint8)

        by = y_band[:, clean_cols]
        cur_vals = cleaned[by, cx[None, :]]
        update_mask = interp_vals > cur_vals
        pixels_cleaned += int(update_mask.sum())
        cleaned[by, cx[None, :]] = np.maximum(cur_vals, interp_vals)

    return cleaned, {"curves_detected": len(curves), "pixels_cleaned": pixels_cleaned}


def make_derule_qa_sheet(page_paths: List[Path], out_path: Path) -> None:
    """Create zoomed before/after comparison sheet on difficult notebook pages."""
    rows: List[Tuple[str, Image.Image, Image.Image, Dict[str, Any]]] = []
    for p in page_paths:
        gray = np.asarray(Image.open(p).convert("L"), dtype=np.uint8)
        cleaned, info = remove_curved_ruled_lines(gray)
        h, w = gray.shape
        # Pick an informative horizontal band in the upper-middle handwriting area
        y0 = int(0.18 * h)
        y1 = min(h, y0 + int(0.16 * h))
        x0 = int(0.08 * w)
        x1 = min(w, int(0.92 * w))
        before = Image.fromarray(gray[y0:y1, x0:x1]).convert("RGB")
        after = Image.fromarray(cleaned[y0:y1, x0:x1]).convert("RGB")
        target_w = 640
        scale = target_w / float(before.width)
        th = max(60, int(round(before.height * scale)))
        before_s = before.resize((target_w, th), Image.Resampling.LANCZOS)
        after_s = after.resize((target_w, th), Image.Resampling.LANCZOS)
        rows.append((p.name, before_s, after_s, info))

    total_h = 34 + sum(r[1].height + 28 for r in rows)
    canvas = Image.new("RGB", (1310, total_h), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text(
        (10, 8),
        "Curved & Straight Rule Removal QA (Left = Original Grayscale, Right = Stroke-Protected De-Ruled)",
        fill="black",
        font=font,
    )
    cur_y = 32
    for name, b_im, a_im, info in rows:
        draw.text(
            (10, cur_y),
            f"{name} | curves={info['curves_detected']} | cleaned_px={info['pixels_cleaned']}",
            fill="navy",
            font=font,
        )
        canvas.paste(b_im, (10, cur_y + 14))
        canvas.paste(a_im, (660, cur_y + 14))
        cur_y += b_im.height + 28

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
