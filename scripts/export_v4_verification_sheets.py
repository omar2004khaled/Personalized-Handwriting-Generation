"""Export prioritized full-width V4 contact sheets from recovered crops, numeric/punct prose, and clean remaining OCR."""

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
    parser.add_argument("--max_items", type=int, default=700)
    parser.add_argument("--per_sheet", type=int, default=20)
    args = parser.parse_args()

    cfg = load_config()
    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    cand_path = manifests_dir / "v4_all_candidates_categorized.jsonl"
    out_dir = Path(cfg["paths"]["outputs_dir"]) / "comparisons" / "v4_verify_sheets"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in cand_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    def _priority_key(r: Dict[str, Any]):
        txt = (r.get("text_ocr") or "").strip()
        n_alpha = sum(c.isalpha() for c in txt)
        n_digit = sum(c.isdigit() for c in txt)
        n_punct = sum(c in ".,?!:;\"'-" for c in txt)
        agree = float(r.get("dual_ocr_agreement") or 0.0)
        conf = float(r.get("ocr_confidence") or 0.0)
        is_cat_a = 1 if r.get("category_v4") == "A_high_confidence" else 0
        is_rec = 1 if r.get("is_recovered") else 0
        has_num_prose = 1 if (n_digit >= 1 and n_alpha >= 6 and not r.get("is_equation")) else 0
        has_long_prose = 1 if (len(txt) >= 35 and n_alpha >= 20 and not r.get("is_equation")) else 0
        has_punct = 1 if (n_punct >= 1 and n_alpha >= 10) else 0
        dup_pen = -1 if r.get("duplicate_warning") else 0
        score = (
            2.0 * is_cat_a
            + 0.45 * is_rec
            + 0.40 * has_num_prose
            + 0.35 * has_long_prose
            + 0.20 * has_punct
            + 1.5 * agree
            + 1.0 * conf
        )
        return (dup_pen, score, n_alpha)

    # Filter out dense equations and garbage before exporting verification sheets
    pool = [
        r
        for r in rows
        if r.get("category_v4") != "C_rejected"
        and not r.get("is_hallucination")
        and not r.get("is_equation")
        and not r.get("duplicate_warning")
        and sum(c.isalpha() for c in (r.get("text_ocr") or "")) >= 8
        and len(r.get("text_ocr") or "") >= 10
        and 160 <= r.get("width_h64", 0) <= 1220
    ]
    pool.sort(key=_priority_key, reverse=True)
    pool = pool[: args.max_items]

    sheet_manifest: List[Dict[str, Any]] = []
    font = ImageFont.load_default()
    num_sheets = (len(pool) + args.per_sheet - 1) // args.per_sheet

    for s_idx in range(num_sheets):
        chunk = pool[s_idx * args.per_sheet : (s_idx + 1) * args.per_sheet]
        canvas_w = 1280
        row_h = 108
        canvas = Image.new("RGB", (canvas_w, 34 + row_h * len(chunk)), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (10, 8),
            f"V4 Verification Sheet {s_idx + 1:03d}/{num_sheets:03d} (Clean/Recovered Crop vs Proposed OCR)",
            fill="black",
            font=font,
        )
        for i, r in enumerate(chunk):
            global_idx = s_idx * args.per_sheet + i + 1
            y = 32 + i * row_h
            im = Image.open(r["image"]).convert("RGB")
            canvas.paste(im.crop((0, 0, min(im.width, 1240), 64)), (12, y + 4))
            agree_s = f"{r['dual_ocr_agreement']:.2f}" if r.get("dual_ocr_agreement") is not None else "NA"
            rec_tag = f"REC({r.get('recovery_method', '')[:10]})" if r.get("is_recovered") else r.get("pool_origin", "")
            meta_line = (
                f"[{global_idx:03d}] {r['id']} | {r.get('category_v4')} | {rec_tag} | conf={r.get('ocr_confidence', 0):.2f} | "
                f"agree={agree_s} | {r['source_pdf']} p{r['page']}\n"
                f"OCR: {r.get('text_ocr', '')}"
            )
            draw.text((12, y + 71), meta_line, fill="darkgreen" if r.get("category_v4") == "A_high_confidence" else "navy", font=font)
            draw.line([(0, y + row_h - 1), (canvas_w, y + row_h - 1)], fill=(215, 215, 215), width=1)
            sheet_manifest.append({**r, "idx": global_idx, "sheet": s_idx + 1})

        canvas.save(out_dir / f"sheet_{s_idx + 1:03d}.png")

    (manifests_dir / "v4_verify_sheets_index.jsonl").write_text(
        "\n".join(json.dumps(x) for x in sheet_manifest) + "\n", encoding="utf-8"
    )
    print(f"Exported {num_sheets} V4 verification sheets ({len(sheet_manifest)} prioritized items) to {out_dir}")


if __name__ == "__main__":
    main()
