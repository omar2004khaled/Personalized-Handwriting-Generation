"""V2 de-ruled line segmentation with intelligent word-gap splitting and non-destructive categorization."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

from src.handwriting_extraction.curved_rule_remover import remove_curved_ruled_lines
from src.handwriting_extraction.orientation import remove_vertical_notebook_borders, trim_crop_vertical_edge_bars
from src.handwriting_extraction.line_extractor import (
    _trim_white_borders,
    deskew_image,
    estimate_skew_angle,
    remove_spiral_and_frame_artifacts,
    resize_height_preserve_aspect,
)

logger = logging.getLogger("personalscript.v2_segmenter")


def _find_widest_word_gap(
    h64_arr: np.ndarray,
    lo_frac: float = 0.30,
    hi_frac: float = 0.70,
    min_gap_px: int = 10,
) -> int | None:
    """Find the midpoint x of the widest white column gap in [lo_frac, hi_frac] at h64."""
    w = h64_arr.shape[1]
    col_ink = (h64_arr < 200).sum(axis=0)
    x_start = int(w * lo_frac)
    x_end = int(w * hi_frac)
    if x_end <= x_start:
        return None

    best_len = 0
    best_mid = None
    in_gap = False
    gap_s = 0
    for x in range(x_start, x_end):
        if col_ink[x] == 0:
            if not in_gap:
                in_gap = True
                gap_s = x
        else:
            if in_gap:
                glen = x - gap_s
                if glen >= min_gap_px and glen > best_len:
                    best_len = glen
                    best_mid = (gap_s + x) // 2
                in_gap = False
    if in_gap:
        glen = x_end - gap_s
        if glen >= min_gap_px and glen > best_len:
            best_mid = (gap_s + x_end) // 2
    return best_mid


def split_long_line_at_word_gaps(
    raw_crop: np.ndarray,
    target_height: int = 64,
    max_h64_w: int = 1150,
    min_gap_px: int = 10,
    depth: int = 0,
) -> List[np.ndarray]:
    """Split a long single-line crop cleanly at inter-word white gaps, preserving left-to-right order."""
    ch, cw = raw_crop.shape
    if ch <= 0 or cw <= 0:
        return []
    h64_w = max(8, int(round(cw * (target_height / float(ch)))))
    if h64_w <= max_h64_w or depth >= 2:
        return [raw_crop]

    h64_img = resize_height_preserve_aspect(Image.fromarray(raw_crop), target_height=target_height)
    h64_arr = np.asarray(h64_img, dtype=np.uint8)
    split_x_h64 = _find_widest_word_gap(h64_arr, min_gap_px=min_gap_px)
    if split_x_h64 is None:
        return [raw_crop]

    split_x_raw = int(round(split_x_h64 * (cw / float(h64_arr.shape[1]))))
    if split_x_raw <= 24 or (cw - split_x_raw) <= 24:
        return [raw_crop]

    left_raw = _trim_white_borders(raw_crop[:, :split_x_raw], ink_thresh=220, pad_x=10, pad_y=4)
    right_raw = _trim_white_borders(raw_crop[:, split_x_raw:], ink_thresh=220, pad_x=10, pad_y=4)

    out: List[np.ndarray] = []
    out.extend(split_long_line_at_word_gaps(left_raw, target_height, max_h64_w, min_gap_px, depth + 1))
    out.extend(split_long_line_at_word_gaps(right_raw, target_height, max_h64_w, min_gap_px, depth + 1))
    return out


def _evaluate_v2_crop(
    crop_h64: np.ndarray,
    raw_h: int,
    max_h64_w: int = 1150,
    is_header_band: bool = False,
) -> Tuple[str, Dict[str, Any]]:
    """Classify v2 crop into candidate_line or a preserved rejection category."""
    _, h64_w = crop_h64.shape
    dark = (crop_h64 < 190).astype(np.uint8)
    ink_ratio = float(dark.mean())
    ys, _ = np.where(dark > 0)
    vert_span = int(ys.max() - ys.min()) if len(ys) > 0 else 0
    horiz_cov = float((dark.sum(axis=0) > 0).mean())
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    glyph_components = sum(1 for lbl in range(1, num_labels) if int(stats[lbl, cv2.CC_STAT_AREA]) >= 6)
    contrast = float(np.percentile(crop_h64, 95) - np.percentile(crop_h64, 5))

    metrics = {
        "h64_w": int(h64_w),
        "glyph_components": int(glyph_components),
        "vertical_span_h64": int(vert_span),
        "horiz_coverage": round(horiz_cov, 3),
        "ink_ratio_h64": round(ink_ratio, 4),
        "contrast_h64": round(contrast, 1),
    }

    if is_header_band:
        return "rejected_header_band", metrics
    if raw_h < 34:
        return "rejected_thin_divider", metrics
    if vert_span < 16:
        return "rejected_thin_divider", metrics
    if h64_w < 140 or h64_w > max_h64_w:
        return "rejected_extreme_width_unsplit", metrics
    if glyph_components < 5:
        return "rejected_too_few_glyphs", metrics
    if horiz_cov < 0.25 or ink_ratio < 0.015 or contrast < 55.0:
        return "rejected_low_ink_or_contrast", metrics
    if ink_ratio > 0.36:
        return "rejected_dense_blob", metrics
    return "candidate_line", metrics


def extract_v2_lines_from_page(
    page_img_path: Path,
    source_pdf: str,
    page_num: int,
    raw_out_dir: Path,
    h64_out_dir: Path,
    target_height: int = 64,
    max_h64_w: int = 1150,
    save_rejected: bool = False,
    strip_vertical_borders: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run curved de-ruling and clean v2 segmentation on one canonical page."""
    gray = np.asarray(Image.open(page_img_path).convert("L"), dtype=np.uint8)
    h, w = gray.shape

    no_margins = remove_spiral_and_frame_artifacts(gray)
    if strip_vertical_borders:
        no_margins = remove_vertical_notebook_borders(no_margins)
    skew = estimate_skew_angle(no_margins)
    deskewed = deskew_image(no_margins, skew)
    cleaned, derule_info = remove_curved_ruled_lines(deskewed)

    ink = (cleaned < 200).astype(np.uint8)
    ink_open = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    row_proj = ink_open.sum(axis=1).astype(np.float32)

    smooth_k = max(3, int(round(5 * (h / 3200.0))) | 1)
    row_smooth = cv2.GaussianBlur(row_proj.reshape(-1, 1), (1, smooth_k), 0).flatten()
    row_thresh = max(5.0, 0.0035 * w)
    active = row_smooth > row_thresh

    spans: List[Tuple[int, int]] = []
    in_span = False
    start = 0
    for y, val in enumerate(active):
        if val and not in_span:
            in_span = True
            start = y
        elif not val and in_span:
            in_span = False
            spans.append((start, y))
    if in_span:
        spans.append((start, h))

    merge_gap = max(6, int(round(12 * (h / 3200.0))))
    merged: List[Tuple[int, int]] = []
    for s0, s1 in spans:
        if not merged:
            merged.append((s0, s1))
        else:
            p0, p1 = merged[-1]
            if (s0 - p1) <= merge_gap and (s1 - p0) < int(0.052 * h):
                merged[-1] = (p0, s1)
            else:
                merged.append((s0, s1))

    min_line_h = max(14, int(round(24 * (h / 3200.0))))
    candidates = [(s0, s1) for s0, s1 in merged if (s1 - s0) >= min_line_h]
    median_h = float(np.median([s1 - s0 for s0, s1 in candidates])) if candidates else 65.0

    final_spans: List[Tuple[int, int]] = []
    for s0, s1 in candidates:
        sh = s1 - s0
        if sh > max(2.1 * median_h, 0.05 * h):
            sub_proj = row_smooth[s0:s1]
            split_pts = [0]
            cursor = min_line_h
            while cursor < sh - min_line_h:
                win_start = max(split_pts[-1] + min_line_h, cursor - 10)
                win_end = min(sh - min_line_h, cursor + 20)
                if win_start < win_end:
                    rel_idx = int(np.argmin(sub_proj[win_start:win_end]))
                    valley_idx = win_start + rel_idx
                    if sub_proj[valley_idx] < 0.28 * float(np.max(sub_proj)):
                        split_pts.append(valley_idx)
                        cursor = valley_idx + min_line_h
                        continue
                cursor += 12
            split_pts.append(sh)
            for a, b in zip(split_pts[:-1], split_pts[1:]):
                if (b - a) >= min_line_h:
                    final_spans.append((s0 + a, s0 + b))
        else:
            final_spans.append((s0, s1))

    raw_out_dir.mkdir(parents=True, exist_ok=True)
    h64_out_dir.mkdir(parents=True, exist_ok=True)
    page_stem = page_img_path.stem
    max_clean_h = max(2.3 * median_h, 0.055 * h)

    records: List[Dict[str, Any]] = []
    reading_order = 0

    for line_idx, (y0, y1) in enumerate(final_spans, start=1):
        pad_y = max(6, int(round(0.15 * (y1 - y0))))
        cy0 = max(0, y0 - pad_y)
        cy1 = min(h, y1 + pad_y)

        band_ink = ink_open[cy0:cy1, :]
        xs = np.where(band_ink.sum(axis=0) > 0)[0]
        if len(xs) == 0:
            continue
        cx0 = max(0, int(xs[0]) - 14)
        cx1 = min(w, int(xs[-1]) + 15)

        crop = cleaned[cy0:cy1, cx0:cx1]
        if strip_vertical_borders:
            crop = trim_crop_vertical_edge_bars(crop)
        crop = _trim_white_borders(crop, ink_thresh=215, pad_x=10, pad_y=6)
        ch, cw = crop.shape
        if ch < min_line_h or cw < 32:
            continue

        is_header = (page_num == 1) and (cy1 < int(0.085 * h))

        # Check tall multi-line / diagram block before splitting horizontally
        if ch > max_clean_h:
            h64_img = resize_height_preserve_aspect(Image.fromarray(crop), target_height=target_height)
            h64_arr = np.asarray(h64_img, dtype=np.uint8)
            _, metrics = _evaluate_v2_crop(h64_arr, ch, max_h64_w=max_h64_w, is_header_band=is_header)
            reading_order += 1
            records.append(
                {
                    "id": f"{page_stem}_L{line_idx:03d}_P1",
                    "source_pdf": source_pdf,
                    "page": page_num,
                    "page_image": str(page_img_path),
                    "line_idx": line_idx,
                    "part_idx": 1,
                    "was_split": False,
                    "reading_order": reading_order,
                    "raw_w": int(cw),
                    "raw_h": int(ch),
                    "width_h64": int(h64_arr.shape[1]),
                    "category": "rejected_header_band" if is_header else "rejected_tall_block_or_diagram",
                    "image": "",
                    "raw_image": "",
                    **metrics,
                }
            )
            continue

        # Intelligently split long valid single lines at word gaps
        sub_crops = split_long_line_at_word_gaps(
            crop,
            target_height=target_height,
            max_h64_w=max_h64_w,
            min_gap_px=10,
        )
        was_split = len(sub_crops) > 1
        for part_idx, sub in enumerate(sub_crops, start=1):
            sh, sw = sub.shape
            if sh < min_line_h or sw < 32:
                continue
            h64_img = resize_height_preserve_aspect(Image.fromarray(sub), target_height=target_height)
            h64_arr = np.asarray(h64_img, dtype=np.uint8)
            cat, metrics = _evaluate_v2_crop(h64_arr, sh, max_h64_w=max_h64_w, is_header_band=is_header)
            reading_order += 1

            raw_path_str = ""
            h64_path_str = ""
            if cat == "candidate_line" or save_rejected:
                fname = f"{page_stem}_L{line_idx:03d}_P{part_idx}.png"
                rp = raw_out_dir / fname
                hp = h64_out_dir / fname
                Image.fromarray(sub).save(rp, format="PNG")
                h64_img.save(hp, format="PNG")
                raw_path_str = str(rp)
                h64_path_str = str(hp)

            records.append(
                {
                    "id": f"{page_stem}_L{line_idx:03d}_P{part_idx}",
                    "source_pdf": source_pdf,
                    "page": page_num,
                    "page_image": str(page_img_path),
                    "line_idx": line_idx,
                    "part_idx": part_idx,
                    "was_split": was_split,
                    "reading_order": reading_order,
                    "raw_w": int(sw),
                    "raw_h": int(sh),
                    "width_h64": int(h64_arr.shape[1]),
                    "category": cat,
                    "image": h64_path_str,
                    "raw_image": raw_path_str,
                    **metrics,
                }
            )

    page_meta = {
        "page_image": str(page_img_path),
        "skew_deg": round(skew, 3),
        "curves_removed": derule_info["curves_detected"],
        "pixels_cleaned": derule_info["pixels_cleaned"],
        "total_crops": len(records),
        "candidate_lines": sum(1 for r in records if r["category"] == "candidate_line"),
    }
    return records, page_meta
