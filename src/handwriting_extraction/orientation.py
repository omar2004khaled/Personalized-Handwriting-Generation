"""Page orientation detection and vertical/frame notebook border removal."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger("personalscript.orientation")


def _extract_candidate_strips(img_pil: Image.Image, max_bands: int = 4) -> List[Image.Image]:
    """Extract horizontal dark-ink text strips for fast orientation OCR scoring."""
    gray = np.asarray(img_pil.convert("L"), dtype=np.uint8)
    h, w = gray.shape
    scale = min(1.0, 1000.0 / max(h, w))
    small = cv2.resize(gray, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape
    # Zero out outer 8% margins
    mx = int(0.08 * sw)
    my = int(0.06 * sh)
    small[:my, :] = 255
    small[-my:, :] = 255
    small[:, :mx] = 255
    small[:, -mx:] = 255

    dark = (small < 175).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    row_sum = dark.sum(axis=1)
    # Identify bands with substantial horizontal text activity
    active = row_sum > max(8, int(0.02 * sw))
    spans: List[Tuple[int, int]] = []
    in_span = False
    s0 = 0
    for y, val in enumerate(active):
        if val and not in_span:
            in_span = True
            s0 = y
        elif not val and in_span:
            in_span = False
            if (y - s0) >= 8:
                spans.append((s0, y))
    if in_span and (sh - s0) >= 8:
        spans.append((s0, sh))

    if not spans:
        return []

    # Sort spans by total ink mass * compactness, pick evenly/top active bands
    scored_spans = []
    for y0, y1 in spans:
        band_ink = int(row_sum[y0:y1].sum())
        if (y1 - y0) > int(0.12 * sh):
            continue
        scored_spans.append((band_ink, y0, y1))
    if not scored_spans:
        scored_spans = [(int(row_sum[y0:y1].sum()), y0, min(y0 + 48, y1)) for y0, y1 in spans]
    scored_spans.sort(reverse=True)
    picked = scored_spans[:max_bands]

    strips: List[Image.Image] = []
    inv_scale = 1.0 / scale
    for _, sy0, sy1 in picked:
        oy0 = max(0, int(round((sy0 - 4) * inv_scale)))
        oy1 = min(h, int(round((sy1 + 4) * inv_scale)))
        crop = img_pil.crop((int(0.06 * w), oy0, int(0.94 * w), oy1)).convert("RGB")
        # Resize height to 64 and cap width for TrOCR
        cw, ch = crop.size
        if ch <= 0 or cw <= 0:
            continue
        nw = max(32, min(460, int(round(cw * (64.0 / ch)))))
        strips.append(crop.resize((nw, 64), Image.Resampling.LANCZOS))
    return strips


def _score_candidate_with_ocr(strips: List[Image.Image], ocr_scorer: Any) -> Dict[str, Any]:
    """Score upright readability of extracted strips via a local TrOCR scorer."""
    if not strips or ocr_scorer is None:
        return {"score": 0.0, "mean_conf": 0.0, "alpha_chars": 0, "texts": []}

    texts: List[str] = []
    confs: List[float] = []
    # ChunkedLocalTrOCR exposes processor + model + device
    import torch

    proc = ocr_scorer.processor
    mod = ocr_scorer.model
    dev = ocr_scorer.device

    pv = proc(images=strips, return_tensors="pt").pixel_values.to(dev)
    if str(dev).startswith("cuda"):
        pv = pv.half()
    with torch.no_grad():
        gen = mod.generate(
            pv,
            max_new_tokens=36,
            return_dict_in_generate=True,
            output_scores=True,
            num_beams=1,
        )
    decoded = proc.batch_decode(gen.sequences, skip_special_tokens=True)
    if gen.scores:
        step_probs = []
        for s_logits in gen.scores:
            probs = torch.softmax(s_logits.float(), dim=-1)
            step_probs.append(probs.max(dim=-1).values.cpu().numpy())
        seq_probs = np.stack(step_probs, axis=1)
        pad_id = proc.tokenizer.pad_token_id or 1
        eos_id = proc.tokenizer.eos_token_id or 2
        tok_ids = gen.sequences[:, 1:].cpu().numpy()
        for row_idx in range(len(decoded)):
            valid = [
                float(seq_probs[row_idx, t])
                for t in range(min(seq_probs.shape[1], tok_ids.shape[1]))
                if int(tok_ids[row_idx, t]) not in (pad_id, eos_id)
            ]
            confs.append(float(np.mean(valid)) if valid else 0.0)
    else:
        confs = [0.0] * len(decoded)

    alpha_total = 0
    for txt in decoded:
        t = " ".join(txt.strip().split())
        texts.append(t)
        alpha_total += sum(c.isalpha() for c in t)

    mean_conf = float(np.mean(confs)) if confs else 0.0
    # Composite score weights both OCR token confidence and alphabetic yield
    score = mean_conf * 2.0 + 0.02 * min(alpha_total, 80)
    return {
        "score": round(score, 4),
        "mean_conf": round(mean_conf, 4),
        "alpha_chars": int(alpha_total),
        "texts": texts,
    }


def detect_and_fix_page_orientation(
    img_pil: Image.Image,
    ocr_scorer: Any = None,
) -> Tuple[Image.Image, int, Dict[str, Any]]:
    """Detect rotated landscape/inverted scans and return (upright_pil, ccw_degrees_applied, info).

    ccw_degrees_applied is in {0, 90, 180, 270} where PIL Image.ROTATE_90 is 90 CCW
    and Image.ROTATE_270 (ROTATE_90_CLOCKWISE) is 270 CCW.
    """
    w, h = img_pil.size
    if w > h:
        # Landscape scan must be rotated 90 CW (270 CCW) or 90 CCW (90 CCW)
        cand_90 = img_pil.transpose(Image.Transpose.ROTATE_90)
        cand_270 = img_pil.transpose(Image.Transpose.ROTATE_270)

        s90 = _score_candidate_with_ocr(_extract_candidate_strips(cand_90), ocr_scorer)
        s270 = _score_candidate_with_ocr(_extract_candidate_strips(cand_270), ocr_scorer)

        # Heuristic ink bias if no OCR scorer supplied (notebook headers usually near top)
        if ocr_scorer is None:
            g90 = np.asarray(cand_90.convert("L"), dtype=np.uint8)
            g270 = np.asarray(cand_270.convert("L"), dtype=np.uint8)
            top_90 = float((g90[: int(0.15 * g90.shape[0]), :] < 180).mean())
            top_270 = float((g270[: int(0.15 * g270.shape[0]), :] < 180).mean())
            choose_90 = top_90 >= top_270
        else:
            choose_90 = s90["score"] >= s270["score"]

        if choose_90:
            return cand_90, 90, {"mode": "landscape_ocr", "rot90": s90, "rot270": s270}
        return cand_270, 270, {"mode": "landscape_ocr", "rot90": s90, "rot270": s270}

    # Portrait scan: optionally verify not upside-down if ocr_scorer is passed and top/bottom flags
    if ocr_scorer is not None:
        gray = np.asarray(img_pil.convert("L"), dtype=np.uint8)
        top_dark = float((gray[: int(0.10 * h), :] < 165).mean())
        bot_dark = float((gray[int(0.90 * h) :, :] < 165).mean())
        # Normal sheets have date/title/ID near top; only check 180 flip if bottom margin is much darker
        if bot_dark > top_dark * 2.2 + 0.008:
            s0 = _score_candidate_with_ocr(_extract_candidate_strips(img_pil), ocr_scorer)
            cand_180 = img_pil.transpose(Image.Transpose.ROTATE_180)
            s180 = _score_candidate_with_ocr(_extract_candidate_strips(cand_180), ocr_scorer)
            if s180["score"] > s0["score"] + 0.35 and s180["alpha_chars"] >= s0["alpha_chars"] + 6:
                return cand_180, 180, {"mode": "portrait_180_flip", "rot0": s0, "rot180": s180}
            return img_pil, 0, {"mode": "portrait_checked", "rot0": s0, "rot180": s180}

    return img_pil, 0, {"mode": "portrait_default"}


def remove_vertical_notebook_borders(gray: np.ndarray) -> np.ndarray:
    """Erase outer vertical notebook frame bars and top/bottom box edges without harming handwriting."""
    out = gray.copy()
    h, w = out.shape
    dark = (out < 160).astype(np.uint8)

    # First catch long vertical margin bars via vertical morphological opening
    vk = max(35, int(round(0.12 * h)))
    vert_bars = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((vk, 1), np.uint8))
    left_limit = int(0.08 * w)
    right_limit = int(0.92 * w)

    # Zero out detected long vertical margin lines strictly inside outer 8% left/right strips
    margin_mask = np.zeros_like(vert_bars)
    margin_mask[:, :left_limit] = vert_bars[:, :left_limit]
    margin_mask[:, right_limit:] = vert_bars[:, right_limit:]
    if np.any(margin_mask):
        margin_dil = cv2.dilate(margin_mask, np.ones((3, 5), np.uint8))
        out[margin_dil > 0] = 255

    # Also check connected components for outer vertical/horizontal frame segments
    dark2 = (out < 155).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark2, connectivity=8)
    top_limit = int(0.07 * h)
    bot_limit = int(0.93 * h)

    for lbl in range(1, num_labels):
        x, y, bw, bh, _ = stats[lbl]
        # Vertical border line in outer 8% margins
        if (x + bw <= left_limit or x >= right_limit) and bh > 0.22 * h and bw <= 0.035 * w:
            out[labels == lbl] = 255
        # Horizontal frame bar in outer 7% top/bottom margins
        elif (y + bh <= top_limit or y >= bot_limit) and bw > 0.35 * w and bh <= 0.03 * h:
            out[labels == lbl] = 255

    return out


def trim_crop_vertical_edge_bars(crop: np.ndarray, edge_px: int = 12) -> np.ndarray:
    """Remove thin full-height vertical border bars at the outer edges of a single line crop."""
    if crop.ndim != 2 or crop.shape[0] < 16 or crop.shape[1] < 32:
        return crop
    out = crop.copy()
    h, w = out.shape
    dark = (out < 175).astype(np.uint8)
    col_cov = dark.sum(axis=0) / float(h)

    # Only trim columns in outer edge_px that cover >= 80% of crop height cleanly separated by <= 4 px bar thickness
    lim = min(edge_px, w // 8)
    for col_range in (range(0, lim), range(w - lim, w)):
        bar_cols = [c for c in col_range if col_cov[c] >= 0.78]
        if 0 < len(bar_cols) <= 6:
            c0 = max(0, min(bar_cols) - 1)
            c1 = min(w, max(bar_cols) + 2)
            out[:, c0:c1] = 255
    return out
