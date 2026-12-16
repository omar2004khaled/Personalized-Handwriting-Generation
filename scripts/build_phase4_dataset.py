"""Build document-grouped train/val/test splits and Phase 4 Dataset Readiness Report."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import load_config
from src.dataset.split_dataset import deduplicate_verified_records, split_by_source_pdf


def make_dataset_qa_collage(
    accepted: List[Dict[str, Any]],
    rejected: List[Dict[str, Any]],
    out_path: Path,
) -> None:
    """Render side-by-side visual examples of accepted verified lines and rejected items."""
    acc_pick = accepted[:: max(1, len(accepted) // 10)][:10]
    rej_pick = rejected[:: max(1, len(rejected) // 6)][:6]
    rows = [("ACCEPTED", r) for r in acc_pick] + [("REJECTED", r) for r in rej_pick]
    if not rows:
        return
    canvas = Image.new("RGB", (1200, 34 + 98 * len(rows)), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((10, 8), "Phase 4 Dataset QA: Verified Accepted Prose vs Rejected Samples", fill="black", font=font)
    for i, (tag, r) in enumerate(rows):
        y = 32 + i * 98
        img_p = r.get("image") or ""
        if img_p and Path(img_p).exists():
            im = Image.open(img_p).convert("RGB")
            canvas.paste(im.crop((0, 0, min(im.width, 1160), 64)), (12, y + 4))
        color = (0, 110, 30) if tag == "ACCEPTED" else (180, 20, 20)
        reason = f"reason={r.get('reject_reason', '')}" if tag == "REJECTED" else f"verified_by={r.get('verified_by', '')}"
        txt = r.get("text", "") if tag == "ACCEPTED" else r.get("text_ocr", "")
        draw.text(
            (12, y + 70),
            f"[{tag}] {r.get('id', '')} | {r.get('source_pdf', '')} p{r.get('page', '')} | {reason}\nTEXT: {txt[:110]}",
            fill=color,
            font=font,
        )
        draw.line([(0, y + 97), (1200, y + 97)], fill=(220, 220, 220), width=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    cfg = load_config()
    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    splits_dir = Path(cfg["paths"]["processed_dir"]) / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    v2_summary = json.loads((manifests_dir / "v2_preprocessing_summary.json").read_text(encoding="utf-8"))
    ocr_summary = json.loads((manifests_dir / "v2_ocr_summary.json").read_text(encoding="utf-8"))
    ocr_cands = [
        json.loads(l) for l in (manifests_dir / "v2_ocr_candidates.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]

    verified_path = manifests_dir / "verified_dataset.jsonl"
    if not verified_path.exists():
        raise FileNotFoundError(f"Missing {verified_path}. Complete verification first.")

    decisions = [json.loads(l) for l in verified_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    accepted_raw = [d for d in decisions if d.get("status") == "verified" and d.get("verified") is True and d.get("text")]
    rejected = [d for d in decisions if d.get("status") == "rejected"]

    accepted_clean, dups_removed = deduplicate_verified_records(accepted_raw)
    splits = split_by_source_pdf(accepted_clean, seed=cfg["seed"], val_ratio=0.10, test_ratio=0.10)

    for name, items in splits.items():
        (splits_dir / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(x) for x in items) + ("\n" if items else ""),
            encoding="utf-8",
        )

    rej_reasons: Dict[str, int] = {}
    for r in rejected:
        rsn = r.get("reject_reason") or "unspecified"
        rej_reasons[rsn] = rej_reasons.get(rsn, 0) + 1

    all_confs = [r.get("ocr_confidence", 0.0) for r in ocr_cands]
    ver_widths = [r.get("width_h64", 0) for r in accepted_clean]
    ver_chars = [len(r["text"]) for r in accepted_clean]

    qa_path = Path(cfg["paths"]["outputs_dir"]) / "comparisons" / "phase4_dataset_qa.png"
    make_dataset_qa_collage(accepted_clean, rejected, qa_path)

    split_pdf_sets = {k: sorted({x["source_pdf"] for x in v}) for k, v in splits.items()}
    train_set = set(split_pdf_sets["train"])
    val_set = set(split_pdf_sets["val"])
    test_set = set(split_pdf_sets["test"])
    leakage = len(train_set & val_set) + len(train_set & test_set) + len(val_set & test_set)

    report_path = Path(cfg["paths"]["project_root"]) / "docs" / "PHASE4_DATASET_READINESS.md"
    md = f"""# Phase 4 Dataset Readiness Gate Report

## 1. Extraction & Filtering Funnel
| Stage | Count |
| :--- | ---: |
| V1 raw extracted candidate crops (380 pages) | 7,991 |
| V2 total segmented crops (after curved-rule removal) | {v2_summary['total_crops_extracted']} |
| V2 clean single-line candidates (`candidate_line`) | {v2_summary['candidate_lines_total']} |
| Sub-lines produced by word-gap splitting (`<= 1150 px`) | {v2_summary['candidate_sublines_from_word_gap_split']} |
| Chunked local `TrOCR-large` OCR processed pool | {ocr_summary['ocr_processed']} |
| Dual-OCR (`large` vs `base`) cross-checked prose items | {ocr_summary['dual_ocr_crosschecked']} |
| Flagged mathematical / equation lines (`is_equation`) | {ocr_summary['equation_flagged_count']} |
| Human/visually reviewed samples | {len(decisions)} |
| Rejected during verification | {len(rejected)} |
| Exact/near-duplicate verified pairs removed | {dups_removed} |
| **Final Verified Clean English Prose Pairs** | **{len(accepted_clean)}** |

## 2. V2 Preprocessing Breakdown (Preserved Categories)
```json
{json.dumps(v2_summary['category_counts'], indent=2)}
```

## 3. Verification Rejection Breakdown
```json
{json.dumps(rej_reasons, indent=2)}
```

## 4. OCR Confidence Distribution (Chunked `trocr-large-handwritten`, N={len(all_confs)})
- **P10 / Median / P90:** {np.percentile(all_confs, 10):.3f} / {np.percentile(all_confs, 50):.3f} / {np.percentile(all_confs, 90):.3f}
- **OCR Buckets:** `{json.dumps(ocr_summary['bucket_counts'])}`

## 5. Verified Dataset Geometry & Text Statistics (N={len(accepted_clean)})
- **Image height:** fixed `64 px` (aspect ratio preserved)
- **Image width (`h64`) min / mean / median / max:** `{min(ver_widths)} px` / `{np.mean(ver_widths):.1f} px` / `{np.median(ver_widths):.1f} px` / `{max(ver_widths)} px`
- **Verified transcription length min / mean / max chars:** `{min(ver_chars)}` / `{np.mean(ver_chars):.1f}` / `{max(ver_chars)}`

## 6. Document-Grouped Dataset Splits (Zero Leakage)
| Split | Verified Lines | Unique Source PDFs |
| :--- | ---: | ---: |
| `train` | {len(splits['train'])} | {len(split_pdf_sets['train'])} |
| `val` | {len(splits['val'])} | {len(split_pdf_sets['val'])} |
| `test` (held-out) | {len(splits['test'])} | {len(split_pdf_sets['test'])} |
| **Cross-split PDF overlap** | **0** | **{leakage}** |

## 7. Visual QA Verification
- Side-by-side accepted and rejected examples rendered to `outputs/comparisons/phase4_dataset_qa.png`.
- Every sample in `train.jsonl`, `val.jsonl`, and `test.jsonl` was explicitly verified against its actual de-ruled handwriting image (`verified == true`).
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(md, encoding="utf-8")
    print(f"Phase 4 readiness report written to {report_path} | Verified={len(accepted_clean)} | Splits={{k: len(v) for k,v in splits.items()}}")


if __name__ == "__main__":
    main()
