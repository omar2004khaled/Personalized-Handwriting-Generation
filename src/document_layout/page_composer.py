"""Separate page layout and realistic paper composition engine for generated handwriting lines."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas as rl_canvas


@dataclass
class PageLayoutConfig:
    page_width_px: int = 1654    # ~200 DPI A4 width
    page_height_px: int = 2339   # ~200 DPI A4 height
    margin_left_px: int = 165
    margin_right_px: int = 120
    margin_top_px: int = 190
    margin_bottom_px: int = 140
    line_height_px: int = 72     # Uniform visual scale across all lines
    line_spacing_px: int = 18    # Vertical gap between lines
    paragraph_extra_gap_px: int = 28
    paper_style: str = "lined_notebook"  # "lined_notebook" | "a4_blank" | "cream_paper"
    jitter_x_px: int = 6
    jitter_y_px: int = 2
    seed: int = 42


def _make_paper_canvas(cfg: PageLayoutConfig, line_y_positions: List[int]) -> Image.Image:
    """Create a realistic blank, cream, or ruled notebook paper background."""
    if cfg.paper_style == "cream_paper":
        base_rgb = (250, 246, 236)
    elif cfg.paper_style == "lined_notebook":
        base_rgb = (252, 252, 249)
    else:
        base_rgb = (255, 255, 255)

    # Subtle paper fiber grain (+/- 2 intensity) for natural non-synthetic appearance
    rng = np.random.default_rng(cfg.seed)
    arr = np.full((cfg.page_height_px, cfg.page_width_px, 3), base_rgb, dtype=np.int16)
    noise = rng.integers(-2, 3, size=(cfg.page_height_px, cfg.page_width_px, 1))
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    page = Image.fromarray(arr)
    draw = ImageDraw.Draw(page)

    if cfg.paper_style == "lined_notebook":
        # Light blue horizontal rules aligned near line baselines + subtle red left margin line
        rule_color = (188, 206, 232)
        margin_color = (224, 172, 172)
        y_curr = cfg.margin_top_px + int(0.76 * cfg.line_height_px)
        step_y = cfg.line_height_px + cfg.line_spacing_px
        while y_curr < (cfg.page_height_px - cfg.margin_bottom_px + 20):
            draw.line([(0, y_curr), (cfg.page_width_px, y_curr)], fill=rule_color, width=2)
            y_curr += step_y
        # Header top rule + left vertical margin rule
        draw.line([(0, cfg.margin_top_px - 36), (cfg.page_width_px, cfg.margin_top_px - 36)], fill=(175, 194, 224), width=2)
        mx = max(40, cfg.margin_left_px - 28)
        draw.line([(mx, 0), (mx, cfg.page_height_px)], fill=margin_color, width=2)

    return page


def _composite_ink_multiply(page: Image.Image, line_im: Image.Image, x: int, y: int) -> None:
    """Multiply-blend dark handwriting strokes smoothly onto paper background without pasting white boxes."""
    pw, ph = page.size
    lw, lh = line_im.size
    if x >= pw or y >= ph or lw <= 0 or lh <= 0:
        return
    crop_w = min(lw, pw - x)
    crop_h = min(lh, ph - y)
    if crop_w <= 0 or crop_h <= 0:
        return

    fg = np.asarray(line_im.crop((0, 0, crop_w, crop_h)).convert("L"), dtype=np.float32) / 255.0
    # Ensure near-white background (>0.92) becomes exactly 1.0 transparent under multiply
    fg = np.where(fg > 0.92, 1.0, fg)
    bg = np.asarray(page.crop((x, y, x + crop_w, y + crop_h)).convert("RGB"), dtype=np.float32)
    blended = np.clip(bg * fg[..., None], 0.0, 255.0).astype(np.uint8)
    page.paste(Image.fromarray(blended), (x, y))


def compose_handwritten_pages(
    line_items: List[Dict[str, Any]],
    cfg: Optional[PageLayoutConfig] = None,
) -> List[Image.Image]:
    """Arrange generated handwriting lines cleanly onto one or more realistic pages."""
    cfg = cfg or PageLayoutConfig()
    rng = random.Random(cfg.seed)
    avail_w = cfg.page_width_px - cfg.margin_left_px - cfg.margin_right_px
    step_y = cfg.line_height_px + cfg.line_spacing_px

    # Scale each generated line proportionally to uniform target line_height_px
    scaled_items: List[Tuple[Image.Image, bool]] = []
    for item in line_items:
        im: Image.Image = item["image"].convert("RGB")
        scale = cfg.line_height_px / float(max(1, im.height))
        new_w = max(8, int(round(im.width * scale)))
        resized = im.resize((new_w, cfg.line_height_px), Image.Resampling.LANCZOS)
        # Only shrink horizontally if a super-long line genuinely exceeds page printable width
        if new_w > avail_w:
            fit_scale = avail_w / float(new_w)
            resized = resized.resize((avail_w, max(16, int(round(cfg.line_height_px * fit_scale)))), Image.Resampling.LANCZOS)
        scaled_items.append((resized, bool(item.get("is_para_start", False))))

    # Paginate into pages while snapping lines naturally to ruled intervals
    pages_lines: List[List[Tuple[int, int, Image.Image]]] = [[]]
    y_cursor = cfg.margin_top_px
    max_y = cfg.page_height_px - cfg.margin_bottom_px - cfg.line_height_px

    for resized, is_para_start in scaled_items:
        if is_para_start and pages_lines[-1]:
            # Snap to next full grid slot for clean paragraph separation on ruled paper
            extra_slots = 1 if cfg.paper_style == "lined_notebook" else 0
            y_cursor += extra_slots * step_y + (0 if extra_slots else cfg.paragraph_extra_gap_px)

        if y_cursor > max_y and pages_lines[-1]:
            pages_lines.append([])
            y_cursor = cfg.margin_top_px

        jx = rng.randint(-cfg.jitter_x_px, cfg.jitter_x_px)
        jy = rng.randint(-cfg.jitter_y_px, cfg.jitter_y_px)
        x_pos = max(12, cfg.margin_left_px + (28 if is_para_start else 0) + jx)
        # Ensure we never overflow right margin
        if x_pos + resized.width > (cfg.page_width_px - cfg.margin_right_px):
            x_pos = max(12, cfg.page_width_px - cfg.margin_right_px - resized.width)

        pages_lines[-1].append((x_pos, y_cursor + jy, resized))
        y_cursor += step_y

    rendered_pages: List[Image.Image] = []
    for p_items in pages_lines:
        bg = _make_paper_canvas(cfg, [y for _, y, _ in p_items])
        for x, y, lim in p_items:
            _composite_ink_multiply(bg, lim, x, y)
        rendered_pages.append(bg)
    return rendered_pages


def export_pages_to_pdf(pages: List[Image.Image], out_pdf_path: Path) -> None:
    """Export rendered PIL pages as a high-resolution A4 multi-page PDF."""
    out_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pw_pt, ph_pt = A4
    c = rl_canvas.Canvas(str(out_pdf_path), pagesize=A4)
    for page in pages:
        c.drawImage(ImageReader(page), 0, 0, width=pw_pt, height=ph_pt)
        c.showPage()
    c.save()
