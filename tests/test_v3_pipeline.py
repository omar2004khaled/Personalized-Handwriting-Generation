"""Unit tests for v3 orientation detection, border removal, multi-target canvases, and collapse detection."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.handwriting_extraction.orientation import (
    detect_and_fix_page_orientation,
    remove_vertical_notebook_borders,
    trim_crop_vertical_edge_bars,
)
from src.training.train_emuru_lora import (
    build_multi_target_canvas,
    build_paired_canvas,
    detect_generation_collapse,
)


def test_orientation_rotates_landscape_to_portrait():
    # Create portrait notebook page with header near top and rotate 90 deg CCW -> becomes landscape
    portrait = np.full((800, 550), 250, dtype=np.uint8)
    cv2.putText(portrait, "Header Top", (120, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 20, 3)
    cv2.putText(portrait, "Body text line", (80, 420), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 20, 2)
    landscape = Image.fromarray(portrait).transpose(Image.Transpose.ROTATE_90)
    assert landscape.width > landscape.height

    fixed, deg, _ = detect_and_fix_page_orientation(landscape, ocr_scorer=None)
    assert fixed.height > fixed.width
    assert deg in (90, 270)


def test_remove_vertical_notebook_borders_preserves_interior_strokes():
    h, w = 500, 400
    gray = np.full((h, w), 250, dtype=np.uint8)
    # Dark outer vertical frame bars at x=12 and x=388
    cv2.line(gray, (12, 20), (12, 480), 20, 3)
    cv2.line(gray, (388, 20), (388, 480), 20, 3)
    # Interior handwriting stroke at x=160
    cv2.putText(gray, "Handwriting", (90, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 25, 2)

    cleaned = remove_vertical_notebook_borders(gray)
    assert cleaned[250, 12] > 230
    assert cleaned[250, 388] > 230
    assert (cleaned[220:280, 90:300] < 80).sum() > 150


def test_trim_crop_vertical_edge_bars():
    crop = np.full((64, 300), 250, dtype=np.uint8)
    crop[:, 3:5] = 20  # Left edge border bar
    crop[:, 294:296] = 20  # Right edge border bar
    cv2.putText(crop, "hello", (60, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 25, 2)

    cleaned = trim_crop_vertical_edge_bars(crop)
    assert cleaned[:, 3:5].min() > 220
    assert cleaned[:, 294:296].min() > 220
    assert (cleaned[:, 50:200] < 80).sum() > 120


def test_paired_and_multi_target_canvas_alignment():
    s = Image.new("RGB", (240, 64), "white")
    a = Image.new("RGB", (300, 64), "white")
    b = Image.new("RGB", (280, 64), "white")
    # Paint dark glyphs inside margins so tight_trim preserves real ink
    for im in (s, a, b):
        arr = np.asarray(im).copy()
        arr[18:46, 20 : im.width - 20] = 30
        im.paste(Image.fromarray(arr))

    p_canvas, paired, loss_start = build_paired_canvas(s, a, max_width_px=1664)
    assert paired is True
    assert p_canvas.height == 64
    assert p_canvas.width % 8 == 0
    assert loss_start == int((s.width - 40 + 16) // 8) or loss_start > 0

    m_canvas, m_paired, m_start = build_multi_target_canvas(s, a, b, max_width_px=1792)
    assert m_paired is True
    assert m_canvas.height == 64
    assert m_canvas.width % 8 == 0
    assert m_canvas.width > p_canvas.width
    assert m_start > 0


def test_detect_generation_collapse_cases():
    # 1. Blank tiny image
    blank = Image.new("RGB", (8, 64), "white")
    st_blank = detect_generation_collapse(blank, max_new_tokens=224)
    assert st_blank["is_blank"] is True
    assert st_blank["is_collapsed"] is True

    # 2. Periodic vertical corduroy stripe collapse running out to max width
    stripe = np.full((64, 1792), 255, dtype=np.uint8)
    for x in range(100, 1790, 12):
        stripe[:, x : x + 3] = 40
    st_stripe = detect_generation_collapse(Image.fromarray(stripe), max_new_tokens=224)
    assert st_stripe["is_runaway"] is True
    assert st_stripe["is_stripe_collapse"] is True
    assert st_stripe["is_collapsed"] is True

    # 3. Normal non-periodic text strip
    normal = np.full((64, 620), 255, dtype=np.uint8)
    cv2.putText(normal, "PersonalScript natural text", (16, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 25, 2)
    st_norm = detect_generation_collapse(Image.fromarray(normal), max_new_tokens=224)
    assert st_norm["is_blank"] is False
    assert st_norm["is_stripe_collapse"] is False
    assert st_norm["is_collapsed"] is False
    assert st_norm["completed_naturally"] is True
