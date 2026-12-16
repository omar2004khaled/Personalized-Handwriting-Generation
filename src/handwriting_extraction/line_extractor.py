"""Line-level handwriting extraction with spiral/border removal and stroke-preserving rule attenuation."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger("personalscript.line_extractor")


def estimate_skew_angle(gray: np.ndarray, max_angle: float = 4.0, step: float = 0.25) -> float:
    """Estimate page skew angle in degrees by maximizing horizontal projection variance."""
    h, w = gray.shape
    scale = min(1.0, 900.0 / max(h, w))
    small = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    # Invert so ink and rules are positive
    inv = np.clip(255.0 - small.astype(np.float32), 0.0, 255.0)
    # Zero out outer 8% margins to reduce binding noise
    mx = int(0.08 * inv.shape[1])
    my = int(0.05 * inv.shape[0])
    inv[:my, :] = 0
    inv[-my:, :] = 0
    inv[:, :mx] = 0
    inv[:, -mx:] = 0

    best_angle = 0.0
    best_score = -1.0
    sh, sw = inv.shape
    center = (sw / 2.0, sh / 2.0)

    angles = np.arange(-max_angle, max_angle + 1e-6, step)
    for ang in angles:
        M = cv2.getRotationMatrix2D(center, float(ang), 1.0)
        rot = cv2.warpAffine(inv, M, (sw, sh), flags=cv2.INTER_LINEAR, borderValue=0.0)
        proj = rot.mean(axis=1)
        score = float(np.var(proj))
        if score > best_score:
            best_score = score
            best_angle = float(ang)
    return best_angle


def deskew_image(gray: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate grayscale page by angle_deg with white border fill."""
    if abs(angle_deg) < 0.15:
        return gray
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(
        gray,
        M,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )


def remove_spiral_and_frame_artifacts(gray: np.ndarray) -> np.ndarray:
    """Mask out left spiral binding coils and large outer rectangular notebook frame borders."""
    out = gray.copy()
    h, w = out.shape

    # Binary dark mask for structural artifact detection
    dark = (out < 150).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)

    left_coil_limit = int(0.085 * w)
    right_edge_limit = int(0.965 * w)

    for lbl in range(1, num_labels):
        x, y, bw, bh, area = stats[lbl]
        touches_left = x <= 4
        touches_right = (x + bw) >= (w - 4)
        touches_top = y <= 4
        touches_bottom = (y + bh) >= (h - 4)

        # 1. Large outer notebook rectangular border frame
        if bw > 0.65 * w and bh > 0.65 * h:
            out[labels == lbl] = 255
            continue

        # 2. Left spiral binding coils / punch holes near left edge
        if (x + bw) <= left_coil_limit and (touches_left or area > 120):
            out[labels == lbl] = 255
            continue

        # 3. Thin edge shadow strips touching borders
        if (touches_left or touches_right or touches_top or touches_bottom) and (
            bw > 0.55 * w or bh > 0.55 * h or x > right_edge_limit
        ):
            out[labels == lbl] = 255
            continue

    # Clean tiny outer margin strip (1.5% on edges) to remove scanner shadows
    mx = max(4, int(0.012 * w))
    my = max(4, int(0.012 * h))
    out[:, :mx] = 255
    out[:, -mx:] = 255
    out[:my, :] = 255
    out[-my:, :] = 255
    return out


def flatten_paper_background(gray: np.ndarray) -> np.ndarray:
    """Gently normalize uneven lighting while preserving ink grayscale tones."""
    h, w = gray.shape
    scale = min(1.0, 600.0 / max(h, w))
    small = cv2.resize(gray, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_AREA)
    # Large morphological closing estimates paper background without ink
    k = max(15, int(round(31 * scale)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    bg_small = cv2.GaussianBlur(bg_small, (0, 0), sigmaX=5.0)
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    bg = np.maximum(bg, 40.0)
    norm = np.clip((gray.astype(np.float32) / bg) * 252.0, 0.0, 255.0)
    return norm.astype(np.uint8)


def attenuate_ruled_lines(gray_norm: np.ndarray, rule_kernel_w: int = 85) -> Tuple[np.ndarray, np.ndarray]:
    """Attenuate horizontal notebook rules while strictly protecting intersecting pen strokes.

    Returns (cleaned_gray, rule_mask_bool).
    """
    dark = np.clip(255.0 - gray_norm.astype(np.float32), 0.0, 255.0).astype(np.uint8)
    # Scale horizontal kernel proportionally to page width (reference 2200 px -> 85 px)
    w = gray_norm.shape[1]
    kw = max(25, int(round(rule_kernel_w * (w / 2200.0))))
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 1))
    rule_strength = cv2.morphologyEx(dark, cv2.MORPH_OPEN, horiz_kernel)

    # Confirm horizontal rule spans across a significant portion of each row
    row_rule_support = (rule_strength > 12).mean(axis=1)
    valid_rule_rows = row_rule_support > 0.18
    if not np.any(valid_rule_rows):
        return gray_norm.copy(), np.zeros_like(gray_norm, dtype=bool)

    rule_filtered = np.zeros_like(rule_strength)
    rule_filtered[valid_rule_rows, :] = rule_strength[valid_rule_rows, :]
    # Dilate vertically by 1 px to catch soft anti-aliased edge of the notebook rule
    rule_band = cv2.dilate(rule_filtered, np.ones((3, 1), np.uint8))

    # Protect actual pen strokes using ink evidence outside the thin rule band
    ink_residual = np.clip(dark.astype(np.int16) - rule_filtered.astype(np.int16), 0, 255).astype(np.uint8)
    # Remove tiny 1-2 px paper speckle before building protection mask
    ink_residual = cv2.morphologyEx(ink_residual, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    strong_ink = np.where(dark > 125, dark, 0).astype(np.uint8)
    protected = np.maximum(ink_residual, strong_ink)
    protected = cv2.dilate(protected, np.ones((5, 3), np.uint8))
    protect_mask = protected > 22

    # Lift unprotected rule pixels back to paper white
    lift = np.where(protect_mask, 0.0, rule_band.astype(np.float32))
    cleaned = np.clip(gray_norm.astype(np.float32) + lift, 0.0, 255.0).astype(np.uint8)
    return cleaned, (lift > 10.0)


def resize_height_preserve_aspect(pil_img: Image.Image, target_height: int = 64) -> Image.Image:
    """Resize PIL image to target_height preserving aspect ratio (no stretching)."""
    w, h = pil_img.size
    if h <= 0 or w <= 0:
        return Image.new("L", (8, target_height), color=255)
    new_w = max(8, int(round(w * (target_height / float(h)))))
    return pil_img.resize((new_w, target_height), Image.Resampling.LANCZOS)


def _trim_white_borders(crop: np.ndarray, ink_thresh: int = 230, pad_x: int = 12, pad_y: int = 6) -> np.ndarray:
    mask = crop < ink_thresh
    if not np.any(mask):
        return crop
    ys, xs = np.where(mask)
    y0 = max(0, int(ys.min()) - pad_y)
    y1 = min(crop.shape[0], int(ys.max()) + 1 + pad_y)
    x0 = max(0, int(xs.min()) - pad_x)
    x1 = min(crop.shape[1], int(xs.max()) + 1 + pad_x)
    return crop[y0:y1, x0:x1]


@dataclass
class ExtractedLine:
    line_idx: int
    bbox: Tuple[int, int, int, int]  # x0, y0, x1, y1 in deskewed page
    raw_w: int
    raw_h: int
    h64_w: int
    aspect_ratio: float
    ink_ratio: float
    contrast: float
    status: str  # "clean" or rejection reason
    raw_image_path: str = ""
    h64_image_path: str = ""


def extract_lines_from_page(
    page_img_path: Path,
    raw_out_dir: Path,
    h64_out_dir: Path,
    target_height: int = 64,
    min_aspect_ratio: float = 2.2,
    save_rejected: bool = False,
) -> Tuple[List[ExtractedLine], Dict[str, Any]]:
    """Preprocess one page image and segment handwritten text lines."""
    pil_rgb = Image.open(page_img_path).convert("L")
    gray = np.asarray(pil_rgb, dtype=np.uint8)
    h, w = gray.shape

    clean_margins = remove_spiral_and_frame_artifacts(gray)
    skew = estimate_skew_angle(clean_margins)
    deskewed = deskew_image(clean_margins, skew)
    norm = flatten_paper_background(deskewed)
    cleaned, _ = attenuate_ruled_lines(norm)

    # Ink binary map for projection segmentation
    ink = (cleaned < 205).astype(np.uint8)
    # Remove isolated 1-2 px speckles before projection
    ink_open = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    row_proj = ink_open.sum(axis=1).astype(np.float32)

    # Smooth row projection slightly to bridge tiny ascender/dot gaps
    smooth_k = max(3, int(round(5 * (h / 3200.0))) | 1)
    row_smooth = cv2.GaussianBlur(row_proj.reshape(-1, 1), (1, smooth_k), 0).flatten()

    row_thresh = max(6.0, 0.004 * w)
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

    # Merge very close vertical spans (e.g. dots above i/j or accents)
    merge_gap = max(6, int(round(12 * (h / 3200.0))))
    merged: List[Tuple[int, int]] = []
    for s0, s1 in spans:
        if not merged:
            merged.append((s0, s1))
        else:
            p0, p1 = merged[-1]
            if (s0 - p1) <= merge_gap and (s1 - p0) < int(0.055 * h):
                merged[-1] = (p0, s1)
            else:
                merged.append((s0, s1))

    # Filter tiny noise bands
    min_line_h = max(14, int(round(24 * (h / 3200.0))))
    candidates = [(s0, s1) for s0, s1 in merged if (s1 - s0) >= min_line_h]
    median_h = float(np.median([s1 - s0 for s0, s1 in candidates])) if candidates else 65.0

    # Split tall spans if there is a clear low-ink valley inside
    final_spans: List[Tuple[int, int]] = []
    for s0, s1 in candidates:
        sh = s1 - s0
        if sh > max(2.1 * median_h, 0.05 * h):
            sub_proj = row_smooth[s0:s1]
            # Look for deep local valleys at least min_line_h apart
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

    results: List[ExtractedLine] = []
    max_clean_h = max(2.3 * median_h, 0.055 * h)

    for idx, (y0, y1) in enumerate(final_spans, start=1):
        pad_y = max(6, int(round(0.15 * (y1 - y0))))
        cy0 = max(0, y0 - pad_y)
        cy1 = min(h, y1 + pad_y)

        band_ink = ink_open[cy0:cy1, :]
        col_proj = band_ink.sum(axis=0)
        xs = np.where(col_proj > 0)[0]
        if len(xs) == 0:
            continue
        cx0 = max(0, int(xs[0]) - 16)
        cx1 = min(w, int(xs[-1]) + 17)

        crop = cleaned[cy0:cy1, cx0:cx1]
        crop = _trim_white_borders(crop, ink_thresh=220, pad_x=12, pad_y=6)
        ch, cw = crop.shape
        if ch < min_line_h or cw < 32:
            continue

        aspect = cw / float(ch)
        ink_ratio = float((crop < 200).mean())
        contrast = float(np.percentile(crop, 95) - np.percentile(crop, 5))

        status = "clean"
        if ch > max_clean_h:
            status = "rejected_tall_block"
        elif aspect < min_aspect_ratio:
            status = "rejected_narrow_aspect"
        elif ink_ratio < 0.012 or contrast < 55.0:
            status = "rejected_low_ink_or_contrast"
        elif ink_ratio > 0.45:
            status = "rejected_dense_blob"

        h64_img = resize_height_preserve_aspect(Image.fromarray(crop), target_height=target_height)
        raw_path = ""
        h64_path = ""
        if status == "clean" or save_rejected:
            fname = f"{page_stem}_line_{idx:03d}.png"
            rp = raw_out_dir / fname
            hp = h64_out_dir / fname
            Image.fromarray(crop).save(rp, format="PNG")
            h64_img.save(hp, format="PNG")
            raw_path = str(rp)
            h64_path = str(hp)

        results.append(
            ExtractedLine(
                line_idx=idx,
                bbox=(cx0, cy0, cx1, cy1),
                raw_w=cw,
                raw_h=ch,
                h64_w=h64_img.width,
                aspect_ratio=round(aspect, 2),
                ink_ratio=round(ink_ratio, 4),
                contrast=round(contrast, 1),
                status=status,
                raw_image_path=raw_path,
                h64_image_path=h64_path,
            )
        )

    meta = {
        "page_image": str(page_img_path),
        "skew_deg": round(skew, 3),
        "median_line_h": round(median_h, 1),
        "total_candidates": len(results),
        "clean_lines": sum(1 for r in results if r.status == "clean"),
    }
    return results, meta
