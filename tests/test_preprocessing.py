"""Unit tests for PDF deduplication and handwriting line preprocessing."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.handwriting_extraction.line_extractor import (
    attenuate_ruled_lines,
    deskew_image,
    estimate_skew_angle,
    extract_lines_from_page,
    resize_height_preserve_aspect,
)
from src.handwriting_extraction.line_filter import evaluate_line_usability
from src.pdf_processing.inventory import compute_dhash, hamming_distance


def test_dhash_exact_and_near_duplicate():
    img1 = Image.new("RGB", (200, 300), "white")
    draw = ImageDraw.Draw(img1)
    draw.rectangle([30, 40, 150, 90], fill="black")
    draw.line([20, 180, 170, 180], fill="black", width=5)

    img2 = img1.copy()
    h1 = compute_dhash(img1)
    h2 = compute_dhash(img2)
    assert hamming_distance(h1, h2) == 0

    # Slight brightness tweak should stay near-duplicate
    arr = np.clip(np.asarray(img1, dtype=np.int16) - 5, 0, 255).astype(np.uint8)
    h3 = compute_dhash(Image.fromarray(arr))
    assert hamming_distance(h1, h3) <= 2

    # Different image should have larger Hamming distance
    img4 = Image.new("RGB", (200, 300), "white")
    draw4 = ImageDraw.Draw(img4)
    draw4.ellipse([40, 120, 160, 260], fill="black")
    h4 = compute_dhash(img4)
    assert hamming_distance(h1, h4) > 6


def test_skew_estimation_and_correction():
    canvas = np.full((600, 800), 255, dtype=np.uint8)
    for y in range(100, 520, 60):
        cv2.line(canvas, (60, y), (740, y), 90, 2)
    M = cv2.getRotationMatrix2D((400, 300), -2.5, 1.0)
    rotated = cv2.warpAffine(canvas, M, (800, 600), borderValue=255)

    est = estimate_skew_angle(rotated, max_angle=4.0, step=0.25)
    assert abs(est - 2.5) <= 0.6
    fixed = deskew_image(rotated, est)
    post_est = estimate_skew_angle(fixed, max_angle=4.0, step=0.25)
    assert abs(post_est) <= 0.5


def test_ruled_line_attenuation_preserves_strokes():
    img = np.full((160, 800), 250, dtype=np.uint8)
    # Draw thin gray horizontal notebook rule across the whole width
    cv2.line(img, (0, 90), (799, 90), 175, 2)
    # Draw intersecting dark vertical/diagonal pen strokes (e.g., letter 't' with crossbar)
    cv2.line(img, (200, 45), (200, 120), 35, 5)
    cv2.line(img, (185, 70), (220, 70), 35, 4)

    cleaned, rule_mask = attenuate_ruled_lines(img, rule_kernel_w=85)
    # Bare rule region away from letters should be lifted near paper white
    assert cleaned[90, 500] > 230
    assert bool(rule_mask[90, 500]) is True
    # Intersecting pen stroke must remain dark and intact
    assert cleaned[90, 200] < 80
    assert cleaned[70, 205] < 80


def test_aspect_ratio_preserving_h64_resize():
    img = Image.new("L", (400, 80), color=255)
    out = resize_height_preserve_aspect(img, target_height=64)
    assert out.size == (320, 64)


def test_line_extractor_smoke_on_synthetic_page(tmp_path: Path):
    page = np.full((1200, 900), 250, dtype=np.uint8)
    # Ruled lines
    for y in range(150, 1050, 90):
        cv2.line(page, (40, y), (860, y), 185, 2)
    # Three synthetic handwritten-like text lines
    for y in (220, 400, 580):
        for x in range(120, 680, 35):
            cv2.putText(page, "ab", (x, y), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.1, 30, 3)

    page_path = tmp_path / "test_page.png"
    Image.fromarray(page).save(page_path)

    lines, meta = extract_lines_from_page(
        page_img_path=page_path,
        raw_out_dir=tmp_path / "raw",
        h64_out_dir=tmp_path / "h64",
    )
    clean_lines = [l for l in lines if l.status == "clean"]
    assert len(clean_lines) >= 3
    for l in clean_lines:
        assert Path(l.h64_image_path).exists()
        im = Image.open(l.h64_image_path)
        assert im.height == 64


def test_line_usability_filter_rejects_divider_accepts_text(tmp_path: Path):
    # 1. Flat horizontal divider bar at h64
    divider = np.full((64, 500), 255, dtype=np.uint8)
    cv2.line(divider, (10, 32), (480, 32), 40, 3)
    div_path = tmp_path / "divider.png"
    Image.fromarray(divider).save(div_path)
    ok_div, reason_div, _ = evaluate_line_usability(div_path, raw_w=1200, raw_h=90)
    assert ok_div is False
    assert reason_div in ("rejected_flat_stroke", "rejected_too_few_glyphs")

    # 2. Multi-character handwritten-like text line at h64
    text_line = np.full((64, 520), 255, dtype=np.uint8)
    cv2.putText(text_line, "hello world test line", (20, 44), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.0, 25, 2)
    txt_path = tmp_path / "text_line.png"
    Image.fromarray(text_line).save(txt_path)
    ok_txt, reason_txt, m = evaluate_line_usability(txt_path, raw_w=1200, raw_h=120)
    assert ok_txt is True, f"Expected usable, got {reason_txt}: {m}"
    assert reason_txt == "usable"
