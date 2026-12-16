"""Post-filter extracted handwriting lines and run stratified local TrOCR probe on usable lines."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import configure_environment, load_config, set_seed, setup_logging

configure_environment(load_config())

from src.handwriting_extraction.line_filter import evaluate_line_usability
from src.transcription.local_ocr import LocalTrOCR, classify_ocr_sample

HALLUCINATION_PHRASES = (
    "not logged in",
    "what links here",
    "this article has multiple",
    "upload file",
    "create account",
    "related changes",
)


def make_contact_sheet(rows: List[Dict[str, Any]], out_path: Path, max_items: int = 24) -> None:
    """Create a readable visual grid of genuinely usable h64 lines with OCR text."""
    picked = rows[:max_items]
    if not picked:
        return
    panel_w = 1120
    row_h = 92
    canvas = Image.new("RGB", (panel_w, row_h * len(picked) + 30), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text(
        (10, 6),
        "Filtered Usable Handwriting Lines (h64) + Local TrOCR Probe (unverified)",
        fill="black",
        font=font,
    )
    for i, r in enumerate(picked):
        y = 28 + i * row_h
        im = Image.open(r["image"]).convert("RGB")
        disp_w = min(im.width, 660)
        canvas.paste(im.crop((0, 0, disp_w, im.height)), (10, y + 4))
        label = (
            f"[{r['category']} | conf={r['ocr_confidence']:.2f} | w={r['width_h64']} | comp={r['glyph_components']}] "
            f"{r['source_pdf']} p{r['page']}#L{r['line_idx']}\n"
            f"OCR: {r['text_ocr'][:95]}"
        )
        draw.text((685, y + 10), label, fill="navy", font=font)
        draw.line([(0, y + row_h - 1), (panel_w, y + row_h - 1)], fill=(220, 220, 220), width=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    cfg = load_config()
    configure_environment(cfg)
    set_seed(cfg["seed"])
    logger = setup_logging(cfg, "filter_lines")

    paths = cfg["paths"]
    ocr_cfg = cfg["ocr"]
    manifests_dir = Path(paths["manifests_dir"])
    extracted_path = manifests_dir / "extracted_lines.jsonl"

    rows = [json.loads(l) for l in extracted_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    logger.info("Evaluating usability across %d extracted line crops...", len(rows))

    reason_counts: Dict[str, int] = {}
    usable_rows: List[Dict[str, Any]] = []
    t0 = time.time()
    for r in rows:
        ok, reason, metrics = evaluate_line_usability(r["image"], r["raw_w"], r["raw_h"])
        r["usable"] = ok
        r["filter_reason"] = reason
        r.update(metrics)
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
        if ok:
            usable_rows.append(r)

    logger.info("Usability filtering done in %.1fs | Counts: %s", time.time() - t0, reason_counts)

    # Stratified sample of 150 usable lines for local TrOCR probe
    sample_n = min(150, len(usable_rows))
    step = max(1, len(usable_rows) // sample_n)
    sample_indices = list(range(0, len(usable_rows), step))[:sample_n]

    ocr = LocalTrOCR(model_repo=ocr_cfg["model_repo"], device="cuda")
    bs = ocr_cfg["batch_size"]
    for start in range(0, len(sample_indices), bs):
        batch_idx = sample_indices[start : start + bs]
        res = ocr.transcribe_batch([usable_rows[i]["image"] for i in batch_idx])
        for i, (txt, conf) in zip(batch_idx, res):
            r = usable_rows[i]
            low = txt.lower()
            if any(p in low for p in HALLUCINATION_PHRASES):
                r["text_ocr"] = txt
                r["ocr_confidence"] = 0.0
                r["category"] = "low_conf_or_math"
            else:
                r["text_ocr"] = txt
                r["ocr_confidence"] = conf
                r["category"] = classify_ocr_sample(
                    txt, conf, ocr_cfg["high_conf_threshold"], ocr_cfg["min_english_chars"]
                )

    # Persist updated manifests
    with extracted_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    usable_path = manifests_dir / "usable_lines.jsonl"
    with usable_path.open("w", encoding="utf-8") as f:
        for r in usable_rows:
            f.write(json.dumps(r) + "\n")

    probed = [usable_rows[i] for i in sample_indices]
    probe_cats: Dict[str, int] = {}
    for r in probed:
        probe_cats[r["category"]] = probe_cats.get(r["category"], 0) + 1

    # Update phase2_summary.json
    summary_path = manifests_dir / "phase2_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    summary.update(
        {
            "usable_lines_total": len(usable_rows),
            "usability_filter_counts": reason_counts,
            "usable_ocr_probe_n": len(probed),
            "usable_ocr_probe_categories": probe_cats,
            "usable_width_h64_median": int(sorted(r["width_h64"] for r in usable_rows)[len(usable_rows) // 2]) if usable_rows else 0,
        }
    )
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Updated phase2_summary.json: %s", summary)

    # Build clean 24-line contact sheet prioritizing high-conf & needs_review usable prose
    high = [r for r in probed if r["category"] == "english_prose_high_conf"]
    mid = [r for r in probed if r["category"] == "needs_review"]
    low = [r for r in probed if r["category"] == "low_conf_or_math"]
    grid_rows = (high[:12] + mid[:10] + low[:4])[:24]
    make_contact_sheet(
        grid_rows,
        Path(paths["outputs_dir"]) / "baseline" / "phase2_extracted_lines_grid.png",
    )


if __name__ == "__main__":
    main()
