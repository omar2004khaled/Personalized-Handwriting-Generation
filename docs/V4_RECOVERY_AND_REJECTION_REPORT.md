# V4 Data Mining, Crop Recovery & Rejection Report

## 1. Recovery & Full-Pool Screening Summary
- **Held-out Test PDFs Strictly Excluded (`0` leakage):** `23` source PDFs
- **Previously Rejected `bad_segmentation` Crops Audited for Recovery:** `338`
  - **Successfully Recovered:** `264`
- **Never-OCR'd `v2_candidate_lines` Screened (`excl. test PDFs`):** `4591`
  - Clean directly: `2010`
  - Recovered from border/clipping defects: `475`
  - Auto-rejected (empty/low-ink/faint/multiline): `2106`
- **Existing Unreviewed Pool Border-Bar Recoveries:** `749`
- **Total Damaged Crops Recovered:** **`1488`** (`490` via canonical page-trace expanded re-segmentation; remaining via V4 edge-bar stripping + stroke-preserving whitening)

## 2. Newly Run Local OCR & Global Categorization (A / B / C)
- **Newly OCR'd Candidates (`TrOCR-large` + `TrOCR-base`):** `3498` (`450.3 s`)
- **Category A — High-Confidence Candidates (`A_high_confidence`):** `93`
- **Category B — Needs Human Verification (`B_needs_human_verification`):** `9639`
- **Category C — Rejected (Preserved in `v4_rejected_preserved.jsonl`, Never Deleted):** `4003` (+ `504` historical non-segmentation rejections preserved)
- **Perceptual Duplicate Warnings (`dHash <= 3`):** `21`

## 3. Visual Recovery QA
- Rendered side-by-side before/after comparison at `outputs/comparisons/v4_recovery_qa.png`.
