# Phase 4 Dataset Readiness Gate Report

## 1. Extraction & Filtering Funnel
| Stage | Count |
| :--- | ---: |
| V1 raw extracted candidate crops (380 pages) | 7,991 |
| V2 total segmented crops (after curved-rule removal) | 32125 |
| V2 clean single-line candidates (`candidate_line`) | 11566 |
| Sub-lines produced by word-gap splitting (`<= 1150 px`) | 10204 |
| Chunked local `TrOCR-large` OCR processed pool | 4808 |
| Dual-OCR (`large` vs `base`) cross-checked prose items | 836 |
| Flagged mathematical / equation lines (`is_equation`) | 2436 |
| Human/visually reviewed samples | 1000 |
| Rejected during verification | 634 |
| Exact/near-duplicate verified pairs removed | 6 |
| **Final Verified Clean English Prose Pairs** | **360** |

## 2. V2 Preprocessing Breakdown (Preserved Categories)
```json
{
  "rejected_header_band": 183,
  "rejected_thin_divider": 2695,
  "candidate_line": 11566,
  "rejected_low_ink_or_contrast": 11060,
  "rejected_tall_block_or_diagram": 279,
  "rejected_extreme_width_unsplit": 2493,
  "rejected_too_few_glyphs": 3838,
  "rejected_dense_blob": 11
}
```

## 3. Verification Rejection Breakdown
```json
{
  "bad_segmentation": 224,
  "uncertain": 30,
  "equation": 329,
  "diagram": 24,
  "unreadable": 22,
  "non_english": 5
}
```

## 4. OCR Confidence Distribution (Chunked `trocr-large-handwritten`, N=4808)
- **P10 / Median / P90:** 0.194 / 0.415 / 0.703
- **OCR Buckets:** `{"equation_or_math": 1049, "prose_needs_review": 2153, "uncertain_or_noisy": 1518, "prose_priority": 88}`

## 5. Verified Dataset Geometry & Text Statistics (N=360)
- **Image height:** fixed `64 px` (aspect ratio preserved)
- **Image width (`h64`) min / mean / median / max:** `368 px` / `772.5 px` / `777.5 px` / `1050 px`
- **Verified transcription length min / mean / max chars:** `7` / `26.1` / `57`

## 6. Document-Grouped Dataset Splits (Zero Leakage)
| Split | Verified Lines | Unique Source PDFs |
| :--- | ---: | ---: |
| `train` | 287 | 18 |
| `val` | 37 | 8 |
| `test` (held-out) | 36 | 23 |
| **Cross-split PDF overlap** | **0** | **0** |

## 7. Visual QA Verification
- Side-by-side accepted and rejected examples rendered to `outputs/comparisons/phase4_dataset_qa.png`.
- Every sample in `train.jsonl`, `val.jsonl`, and `test.jsonl` was explicitly verified against its actual de-ruled handwriting image (`verified == true`).
