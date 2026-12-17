# V3 New 180 Images Integration Report

## 1. Discovery, Orientation & Duplicate Audit
- **Source Folder Inspected (Read-Only):** `E:\pdfs\new\` containing `180` `.jpg` scans (`new_1.jpg`–`new_180.jpg`, RGB, `1983–3395 × 1964–3592 px`, 0 EXIF orientation tags).
- **Companion Archives Noted (Not Re-Rendered):** `E:\pdfs\new.pdf` (`180` pages) and `E:\pdfs\new.zip` contain the identical 180 scans; processing `E:\pdfs\new\*.jpg` directly avoided PDF rasterization loss.
- **Orientation Correction (`src/handwriting_extraction/orientation.py`):**
  - `24` landscape (`w > h`) scans were rotated upright (`12 × 90° CCW`, `12 × 270° CCW / 90° CW`).
  - All `180` oriented thumbnails were visually inspected across 3 sheets (`v3_new180_all_pages_p1..3.png`), catching `5` landscape flip ambiguities (`new_24`, `new_29`, `new_73`, `new_95`, `new_165`) and `1` inverted portrait scan (`new_094`), all corrected and re-verified (`0` remaining upside-down pages).
- **Perceptual Duplicate Removal (`dHash`):**
  - Cross-duplicates vs. existing `380` canonical pages (`data/rendered_pages`): **0**.
  - Internal near-duplicates removed within the 180 scans: **2** (`new_154.jpg` matched `new_153.png` at `dHash=5`; `new_135.jpg` visually confirmed identical to `new_134.png` at `dHash=8`).
  - **Canonical unique new pages processed:** **178**.

## 2. Preprocessing, De-Ruling & Line Segmentation
- **Pipeline:** Spiral/frame removal + outer vertical notebook border stripping (`remove_vertical_notebook_borders`, `trim_crop_vertical_edge_bars`) + skew estimation/deskew + 24-slice curved ruled-line removal (`remove_curved_ruled_lines`) + word-gap line splitting (`<= 1150 px` at `h64`).
- **QA Sheet:** `outputs/comparisons/v3_new180_derule_qa.png` visually confirmed complete ruled-line and outer frame removal while keeping crossing pen strokes and punctuation intact.
- **Segmentation Funnel (`178` pages):**
  - Total segmented crops: **16,990**
  - Clean `candidate_line` crops saved: **6,780** (`5,946` produced by word-gap splitting)
  - Preserved rejected categories: `rejected_low_ink_or_contrast`: `4,717`, `rejected_extreme_width_unsplit`: `2,339`, `rejected_too_few_glyphs`: `1,955`, `rejected_thin_divider`: `1,021`, `rejected_tall_block_or_diagram`: `177`, `rejected_dense_blob`: `1`.

## 3. Local Chunked OCR Results
- **Models (100% Local):** `microsoft/trocr-large-handwritten` (`fp16`, word-gap chunked `<= 460 px` with `24 px` vertical white pad) on all `6,780` candidates, plus `microsoft/trocr-base-handwritten` dual-OCR cross-check on `4,305` non-hallucination prose candidates (`979.3 s` total).
- **Confidence Distribution (`TrOCR-large`):** `P10 = 0.1671`, `Median = 0.3682`, `P90 = 0.6604`.
- **OCR Buckets:** `prose_priority: 76`, `prose_needs_review: 4,164`, `equation_or_math: 1,131` (`2,399` total math-flagged), `uncertain_or_noisy: 1,409` (`4` hallucinations flagged).

## 4. Strict Visual Verification & Review Queue
- Top `700` ranked prose candidates (prioritizing clean prose, longer lines, and non-equation numeric/punctuation lines) were exported into `outputs/comparisons/v3_verify_sheets/sheet_001..035.png`.
- **Human/Visual Audit Policy:** Zero OCR predictions were auto-accepted. Lines `001`–`500` (sheets 1–25) were pixel-verified one by one:
  - **Visually Verified & Accepted (new raw):** **252** pairs (`data/manifests/v3_new180_verified.jsonl`)
  - **Rejected:** **248** pairs (`bad_segmentation: 154` [primarily residual outer margin double bars or clipped ascenders], `equation: 42`, `uncertain: 29`, `unreadable: 17`, `diagram: 4`, `non_english: 1`, `duplicate: 1`)
  - **Deferred Human Review Queue:** **6,280** unreviewed OCR candidates preserved in `data/manifests/v3_new180_review_queue.jsonl` (ready for `scripts/launch_review_ui.py --candidates data/manifests/v3_new180_review_queue.jsonl --verified data/manifests/v3_new180_verified.jsonl`).
- **Post-Merge Deduplication & Final Count:** After removing `19` cross/internal text and `dHash <= 3` duplicates against the original `360` verified pairs, **233 unique new verified pairs** were added, yielding **593 total verified pairs** (`487` train / `70` val / `36` untouched held-out test).
