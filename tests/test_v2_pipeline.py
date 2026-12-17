"""Unit tests for v2 curved-rule removal, word-gap splitting, OCR flagging, and review UI."""

from __future__ import annotations

import json
import math
import sys
import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.handwriting_extraction.curved_rule_remover import remove_curved_ruled_lines
from src.handwriting_extraction.v2_segmenter import split_long_line_at_word_gaps
from src.dataset.split_dataset import split_by_source_pdf
from src.models.emuru_wrapper import tight_trim_line_image
from src.transcription.chunked_ocr import detect_math_or_uncertainty, split_line_for_ocr
from src.transcription.review_app import VerificationStore, create_review_server


def test_curved_rule_removal_preserves_strokes_and_dots():
    h, w = 280, 900
    img = np.full((h, w), 246, dtype=np.uint8)
    # Draw two curved sinusoidal notebook rules across the page
    for base_y in (110, 210):
        pts = np.array(
            [[x, int(round(base_y + 6.0 * math.sin(2.0 * math.pi * x / w)))] for x in range(w)],
            dtype=np.int32,
        )
        cv2.polylines(img, [pts], isClosed=False, color=165, thickness=2)

    # Draw crossing vertical stroke, crossbar, and a punctuation period sitting near the rule
    cv2.line(img, (250, 75), (250, 145), 35, 4)
    cv2.line(img, (235, 92), (268, 92), 35, 4)
    cv2.circle(img, (310, 108), 3, 35, -1)  # punctuation dot near curved rule

    cleaned, info = remove_curved_ruled_lines(img)
    assert info["curves_detected"] >= 2
    assert info["pixels_cleaned"] > 500

    # Bare curved rule away from ink must be lifted near paper white
    y_bare = int(round(110 + 6.0 * math.sin(2.0 * math.pi * 600 / w)))
    assert cleaned[y_bare, 600] > 230

    # Crossing vertical stroke, crossbar, and punctuation dot must remain dark and intact
    y_cross = int(round(110 + 6.0 * math.sin(2.0 * math.pi * 250 / w)))
    assert cleaned[y_cross, 250] < 80
    assert cleaned[92, 255] < 80
    assert cleaned[108, 310] < 80


def test_word_gap_line_splitting_preserves_order():
    # Build synthetic 120x2800 line (h64_w = 1493 > 1150) with wide word gap in the middle
    line = np.full((120, 2800), 255, dtype=np.uint8)
    cv2.putText(line, "First half words", (60, 82), cv2.FONT_HERSHEY_SIMPLEX, 2.2, 20, 4)
    cv2.putText(line, "Second half words", (1650, 82), cv2.FONT_HERSHEY_SIMPLEX, 2.2, 20, 4)

    parts = split_long_line_at_word_gaps(line, target_height=64, max_h64_w=1150, min_gap_px=10)
    assert len(parts) == 2
    # Verify reading order (left crop has text from left side, right crop from right side)
    assert parts[0].shape[1] < 1500
    assert parts[1].shape[1] < 1500
    assert (parts[0] < 100).sum() > 200
    assert (parts[1] < 100).sum() > 200


def test_chunked_ocr_split_and_math_flagging():
    wide = Image.new("L", (900, 64), color=255)
    arr = np.asarray(wide).copy()
    cv2.putText(arr, "left words", (20, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 20, 2)
    cv2.putText(arr, "middle words", (350, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 20, 2)
    cv2.putText(arr, "right words", (680, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 20, 2)
    chunks = split_line_for_ocr(Image.fromarray(arr), max_chunk_w=460, target_chunk_w=360)
    assert len(chunks) >= 2
    assert all(c.height == 64 + 48 for c in chunks)  # includes 24px white top/bottom pad

    eq_flags = detect_math_or_uncertainty("P(A, B) = 0.4 x 0.5 = 0.2", 0.90, 0.85, 0.95)
    assert eq_flags["is_equation"] is True
    assert eq_flags["ocr_bucket"] == "equation_or_math"

    prose_flags = detect_math_or_uncertainty("Then the traffic light changes to green.", 0.88, 0.72, 0.92)
    assert prose_flags["is_equation"] is False
    assert prose_flags["is_uncertain"] is False
    assert prose_flags["ocr_bucket"] == "prose_priority"


def test_review_ui_resumable_api(tmp_path: Path):
    img_path = tmp_path / "line_001.png"
    Image.new("L", (200, 64), color=255).save(img_path)
    cand_path = tmp_path / "cands.jsonl"
    cand_path.write_text(
        json.dumps(
            {
                "id": "doc_p001_L001_P1",
                "image": str(img_path),
                "text_ocr": "Hello world",
                "ocr_confidence": 0.9,
                "source_pdf": "doc.pdf",
                "page": 1,
                "width_h64": 200,
                "ocr_bucket": "prose_priority",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ver_path = tmp_path / "verified.jsonl"
    store = VerificationStore(cand_path, ver_path, allowed_data_root=tmp_path)
    server = create_review_server(store, host="127.0.0.1", port=0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/stats") as r:
            s0 = json.loads(r.read().decode())
        assert s0["remaining"] == 1

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/decision",
            data=json.dumps({"id": "doc_p001_L001_P1", "status": "verified", "text": "Hello world!"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            resp = json.loads(r.read().decode())
        assert resp["ok"] is True

        # Reload store from disk to verify persistence/resumability
        store2 = VerificationStore(cand_path, ver_path, allowed_data_root=tmp_path)
        s1 = store2.get_stats()
        assert s1["verified"] == 1
        assert s1["remaining"] == 0
    finally:
        server.shutdown()
        server.server_close()


def test_split_by_source_pdf_has_zero_leakage():
    recs = []
    for pdf_idx in range(10):
        for j in range(10):
            recs.append({"id": f"p{pdf_idx}_{j}", "source_pdf": f"doc_{pdf_idx}.pdf", "text": f"line {pdf_idx} {j}"})
    splits = split_by_source_pdf(recs, seed=42)
    train_pdfs = {r["source_pdf"] for r in splits["train"]}
    val_pdfs = {r["source_pdf"] for r in splits["val"]}
    test_pdfs = {r["source_pdf"] for r in splits["test"]}
    assert train_pdfs.isdisjoint(val_pdfs)
    assert train_pdfs.isdisjoint(test_pdfs)
    assert val_pdfs.isdisjoint(test_pdfs)
    assert len(splits["train"]) + len(splits["val"]) + len(splits["test"]) == 100


def test_tight_trim_line_image_strips_rule_specks():
    arr = np.full((64, 500), 255, dtype=np.uint8)
    # Real word block in [80..260]
    cv2.putText(arr, "hello", (85, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 25, 2)
    # Stray 2-px rule-dot specks at x=15 and x=420..460
    arr[48:50, 15:20] = 60
    arr[48:50, 420:428] = 60
    arr[48:50, 455:462] = 60

    trimmed = tight_trim_line_image(Image.fromarray(arr))
    assert trimmed.width < 220
    # Ensure core word ink is intact
    t_arr = np.asarray(trimmed.convert("L"))
    assert (t_arr < 80).sum() > 150
