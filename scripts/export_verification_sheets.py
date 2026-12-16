"""Export legible full-width verification sheets for visual inspection & transcription auditing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_items", type=int, default=600)
    parser.add_argument("--per_sheet", type=int, default=20)
    parser.add_argument("--skip_reviewed", action="store_true")
    parser.add_argument("--sheet_offset", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config()
    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    cand_path = manifests_dir / "v2_ocr_candidates.jsonl"
    out_dir = Path(cfg["paths"]["outputs_dir"]) / "comparisons" / "verify_sheets"
    out_dir.mkdir(parents=True, exist_ok=True)

    reviewed_ids = set()
    ver_path = manifests_dir / "verified_dataset.jsonl"
    if args.skip_reviewed and ver_path.exists():
        reviewed_ids = {json.loads(l)["id"] for l in ver_path.read_text(encoding="utf-8").splitlines() if l.strip()}

    rows = [json.loads(l) for l in cand_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Filter out hallucinations & heavy equations first, rank by prose_priority -> confidence -> dual agreement
    pool = [
        r
        for r in rows
        if r["id"] not in reviewed_ids
        and not r.get("is_hallucination")
        and not r.get("is_equation")
        and sum(c.isalpha() for c in r.get("text_ocr", "")) >= 10
        and len(r.get("text_ocr", "")) >= 10
        and 200 <= r.get("width_h64", 0) <= 1150
    ]
    pool.sort(
        key=lambda r: (
            1 if r.get("ocr_bucket") == "prose_priority" else 0,
            r.get("dual_ocr_agreement") if r.get("dual_ocr_agreement") is not None else 0.0,
            r.get("ocr_confidence", 0.0),
            sum(c.isalpha() for c in r.get("text_ocr", "")) / max(1, len(r.get("text_ocr", ""))),
        ),
        reverse=True,
    )
    pool = pool[: args.max_items]

    # Save indexed manifest for sheets so visual review maps 1:1 back to IDs
    sheet_manifest = []
    font = ImageFont.load_default()
    num_sheets = (len(pool) + args.per_sheet - 1) // args.per_sheet

    for s_idx in range(num_sheets):
        chunk = pool[s_idx * args.per_sheet : (s_idx + 1) * args.per_sheet]
        canvas_w = 1220
        row_h = 104
        canvas = Image.new("RGB", (canvas_w, 34 + row_h * len(chunk)), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (10, 8),
            f"Verification Sheet {s_idx + 1:03d}/{num_sheets:03d} (Full-Width De-Ruled Line vs Predicted OCR)",
            fill="black",
            font=font,
        )
        for i, r in enumerate(chunk):
            global_idx = args.sheet_offset * args.per_sheet + s_idx * args.per_sheet + i + 1
            y = 32 + i * row_h
            im = Image.open(r["image"]).convert("RGB")
            canvas.paste(im.crop((0, 0, min(im.width, 1190), 64)), (12, y + 4))
            agree_s = f"{r['dual_ocr_agreement']:.2f}" if r.get("dual_ocr_agreement") is not None else "NA"
            meta_line = (
                f"[{global_idx:03d}] id={r['id']} | conf={r['ocr_confidence']:.2f} | agree={agree_s} | "
                f"{r['source_pdf']} p{r['page']}\n"
                f"OCR: {r['text_ocr']}"
            )
            draw.text((12, y + 71), meta_line, fill="navy", font=font)
            draw.line([(0, y + row_h - 1), (canvas_w, y + row_h - 1)], fill=(215, 215, 215), width=1)
            sheet_manifest.append({"idx": global_idx, "sheet": args.sheet_offset + s_idx + 1, **r})

        canvas.save(out_dir / f"sheet_{args.sheet_offset + s_idx + 1:03d}.png")

    idx_path = manifests_dir / "verify_sheets_index.jsonl"
    existing = []
    if args.skip_reviewed and idx_path.exists():
        existing = [json.loads(l) for l in idx_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    idx_path.write_text(
        "\n".join(json.dumps(x) for x in (existing + sheet_manifest)) + "\n", encoding="utf-8"
    )
    print(f"Exported {num_sheets} verification sheets ({len(sheet_manifest)} lines) to {out_dir}")


if __name__ == "__main__":
    main()
