"""Unit tests for V4 quality analysis, whitening, crop recovery, page composer, and cloud bundle hygiene."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.document_layout.page_composer import PageLayoutConfig, compose_handwritten_pages, export_pages_to_pdf
from src.generation.line_generator import wrap_paragraph_text
from src.handwriting_extraction.v4_cleaner import (
    analyze_line_quality,
    clean_and_whiten_line_v4,
    strip_outer_vertical_bars,
)


def test_v4_cleaner_strips_bars_and_lifts_haze_preserving_strokes():
    arr = np.full((64, 320), 236, dtype=np.uint8)
    arr[:, 4:7] = 30   # left notebook frame bar
    arr[:, 312:315] = 30  # right notebook frame bar
    cv2.putText(arr, "Clean text", (45, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 25, 2)
    cv2.circle(arr, (220, 46), 3, 25, -1)  # punctuation dot

    qm_before = analyze_line_quality(arr)
    assert "border_bar" in qm_before["quality_flags"]

    cleaned, meta = clean_and_whiten_line_v4(arr)
    assert meta["bars_removed_cols"] >= 6
    assert cleaned[10, 10] == 255  # background lifted cleanly
    assert cleaned[46, 220] < 80   # punctuation dot preserved
    assert (cleaned[:, 45:230] < 80).sum() > 150  # strokes intact

    qm_after = analyze_line_quality(cleaned)
    assert qm_after["is_clean"] is True
    assert "border_bar" not in qm_after["quality_flags"]


def test_analyze_line_quality_catches_empty_and_multiline():
    empty = np.full((64, 240), 252, dtype=np.uint8)
    q_empty = analyze_line_quality(empty)
    assert q_empty["is_clean"] is False
    assert "empty" in q_empty["quality_flags"]

    multi = np.full((90, 300), 255, dtype=np.uint8)
    cv2.putText(multi, "Top line text", (20, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 20, 2)
    cv2.putText(multi, "Bottom line text", (20, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 20, 2)
    q_multi = analyze_line_quality(multi)
    assert "merged_multiline" in q_multi["quality_flags"]


def test_wrap_and_compose_multipage_pdf(tmp_path: Path):
    text = ("This is a clean sentence used to verify wrapping and multi-page rendering. " * 25).strip()
    wrapped = wrap_paragraph_text(text + "\n\nSecond paragraph starts cleanly here.", max_chars=48)
    assert len(wrapped) > 25
    assert any(w["is_para_start"] for w in wrapped)

    line_items = []
    for w in wrapped:
        im = Image.new("RGB", (600, 64), "white")
        line_items.append({"text": w["text"], "is_para_start": w["is_para_start"], "image": im})

    cfg = PageLayoutConfig(paper_style="lined_notebook", seed=42)
    pages = compose_handwritten_pages(line_items, cfg=cfg)
    assert len(pages) >= 2
    assert all(p.size == (cfg.page_width_px, cfg.page_height_px) for p in pages)

    pdf_out = tmp_path / "test_doc.pdf"
    export_pages_to_pdf(pages, pdf_out)
    assert pdf_out.exists() and pdf_out.stat().st_size > 5000


def test_cloud_notebook_json_valid():
    nb_path = Path(r"E:\project\notebooks\PersonalScript_V4_Cloud_GPU_Train.ipynb")
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8


def test_splits_v4_zero_leakage_and_cloud_bundle_hygiene():
    sp4 = Path(r"E:\project\data\processed\splits_v4")
    sp3 = Path(r"E:\project\data\processed\splits_v3")
    assert (sp4 / "train.jsonl").exists()
    assert (sp4 / "val.jsonl").exists()
    assert (sp4 / "test.jsonl").exists()

    def _load(p: Path):
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

    tr, va, te = _load(sp4 / "train.jsonl"), _load(sp4 / "val.jsonl"), _load(sp4 / "test.jsonl")
    assert len(te) == 36
    assert (sp4 / "test.jsonl").read_text(encoding="utf-8") == (sp3 / "test.jsonl").read_text(encoding="utf-8")

    tr_pdfs = {r.get("source_pdf") for r in tr}
    va_pdfs = {r.get("source_pdf") for r in va}
    te_pdfs = {r.get("source_pdf") for r in te}
    assert not (tr_pdfs & va_pdfs)
    assert not (tr_pdfs & te_pdfs)
    assert not (va_pdfs & te_pdfs)

    bundle = Path(r"E:\project\data\cloud_bundle\personalscript_v4_private")
    assert bundle.exists()
    all_files = [p for p in bundle.rglob("*") if p.is_file()]
    assert not any(p.suffix.lower() == ".pdf" for p in all_files)
    assert not any(p.name.lower() in ("kaggle.json", ".env") or "token" in p.name.lower() for p in all_files)

    pdf_doc = Path(r"E:\project\outputs\documents\test_multipage_doc.pdf")
    assert pdf_doc.exists() and pdf_doc.stat().st_size > 10000
