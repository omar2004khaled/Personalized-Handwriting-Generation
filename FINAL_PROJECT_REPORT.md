# PersonalScript AI — Final Project Report

**Status:** Complete Local Pipeline Delivered · Fair 40-Prompt & Full-Page Visual Audit Completed · Private Cloud GPU Training Package Ready (`emuru_v4` Pending User 1-Time Kaggle/Colab Authorization)  
**Overall Quality Verdict:** **PARTIAL** — Full data mining/recovery (`747` verified pairs, zero leakage), V4 whitening (`+0.57 dB` VAE PSNR), Part 5 root-cause diagnosis, decoupled multi-page PDF generation, and all `22` automated tests pass, while `emuru_pilot_v3` Step 50 still exhibits style-reference sensitivity, line-scale truncation (`MAXLEN=1856 px`), and periodic stripe/prefix artifacts requiring the prepared private Cloud GPU `emuru_v4` run before declaring production-grade single-writer mastery.

---

## 1. Executive Summary & Preservation Guarantees

- **Original assets preserved untouched:** `E:\pdfs`, `E:\pdfs\new`, `data\extracted_lines\h64`, original `verified_dataset.jsonl`, `splits/`, `splits_v3/`, `models\hf_cache`, `emuru_pilot_v1`, `emuru_pilot_v2`, and `emuru_pilot_v3` (`Step 50` `best_adapter`).
- **Backups created:** 21 prior manifests copied to `E:\project\data\manifests_backup_v3\` before V4 mining.
- **Privacy enforced:** Zero handwriting PDFs, images, datasets, or credentials were uploaded externally. All OCR, diagnostics, evaluations, and page generation ran strictly locally on `NVIDIA GeForce RTX 3060 Laptop GPU` (`6,143.5 MiB` VRAM). The prepared Kaggle/Colab bundle (`personalscript_v4_private.zip`) enforces `"isPrivate": true`, excludes all `.pdf` files, and contains zero credentials.

---

## 2. Part 9 Required Questions — Verified Answers

1. **How many original images and candidate crops were processed?**  
   Strict exclusion of the `23` held-out test PDFs yielded `338` previously rejected `bad_segmentation` crops, `4,591` never-OCR'd `v2_candidate_lines`, plus `749` existing unreviewed pool items needing border removal — alongside the `593` existing verified pairs and `380` canonical pages used for page-trace recovery. Local `TrOCR-large` + `TrOCR-base` OCR ran on **`3,498`** clean/recovered candidates (`450.3 s`). Across all candidate pools, **`93`** landed in `A_high_confidence`, **`9,639`** in `B_needs_human_verification`, **`4,003`** in `C_rejected`, plus **`21`** perceptual duplicate warnings (`dHash <= 3`).

2. **How many empty, damaged, merged, and duplicate crops were found?**  
   From the `4,591` never-OCR'd v2 candidates screened by `v4_cleaner.analyze_line_quality`, `2,010` were directly clean, `475` had recoverable border/clipping defects, and `2,106` were auto-rejected (empty, very low ink/faint, or merged multiline). Across all unreviewed pools, `4,003` total candidates were placed into `C_rejected` (preserving `504` historical non-segmentation rejections in `data\manifests\v4_rejected_preserved.jsonl`), and `21` near-duplicate warnings were flagged during mining (plus `1` duplicate dropped when merging newly verified pairs into the V4 dataset).

3. **How many damaged crops were successfully recovered?**  
   **`1,488`** damaged crops were recovered (`264` of `338` historical `bad_segmentation`, `475` from un-OCR'd `v2_candidate_lines`, and `749` from existing unreviewed border recoveries; **`490`** recovered via canonical page-trace re-segmentation and the rest via V4 vertical edge-bar stripping + stroke-preserving background whitening).

4. **How many new verified pairs were added?**  
   Visual inspection across `30` prioritized HTML/contact-sheet pages (`600` items audited pixel-by-pixel via `outputs\comparisons\v4_verify_sheets\sheet_001..030.png`) produced `155` pixel-verified new pairs (`445` strictly rejected). After deduplication (`1` removed), **`154` unique verified pairs** were added.

5. **What is the final dataset size?**  
   **`747` verified handwriting-transcription pairs** ([`final_verified_dataset_v4.jsonl`](file:///E:/project/data/manifests/final_verified_dataset_v4.jsonl)) on pure-white V4 canvases (`splits_v4`):
   - **Train:** `595` pairs across `27` unique source PDFs (`58` with digits, `185` with punctuation, `73` long `>= 38` chars).
   - **Validation:** `116` pairs across `19` unique source PDFs (`14` with digits, `40` with punctuation, `19` long `>= 38` chars).
   - **Test (held-out untouched verbatim from `splits_v3`):** `36` pairs across `23` unique source PDFs (`8` with digits, `16` with punctuation, `8` long `>= 38` chars).
   - **Zero-leakage check:** `source_pdf_overlap = 0`, `dhash_le3_overlap = 0` (also enforced in automated pytest).
   - **Remaining unreviewed queue:** `9,132` candidate crops preserved in [`v4_review_queue.jsonl`](file:///E:/project/data/manifests/v4_review_queue.jsonl) for future expansion via `src\transcription\review_app.py`.

6. **What data was excluded and why?**  
   Empty crops, hairline rule-only/border-only boxes, severe unrecoverable clipping, merged multiline blocks that failed re-segmentation, unreadable scans, and unverified OCR predictions (`4,003` `C_rejected` + `504` historical rejections in [`v4_rejected_preserved.jsonl`](file:///E:/project/data/manifests/v4_rejected_preserved.jsonl)). None were deleted, and zero uncertain OCR predictions entered training.

7. **What was frozen and what was trained?**  
   - **Pretrained backbone:** Official `blowing-up-groundhogs/emuru` (`google-t5/t5-large` + `google/byt5-small` + `blowing-up-groundhogs/emuru_vae`), loaded cleanly (`769` tensors, `0` missing, `0` unexpected).
   - **Pilot v3 (`emuru_pilot_v3`, active best checkpoint Step 50):** Frozen `vae` (`AutoencoderKL`), frozen `T5` base weights, frozen `vae_to_t5` / `t5_to_vae` / `sos` / `padding_token` / `padding_token_threshold`; trained only T5 LoRA (`r=16`, `lora_alpha=16`, `lora_dropout=0.05`, targets `["q","k","v","o","wi","wo"]`, `17,301,504` trainable / `737,239,156` total parameters = `2.35%`).
   - **V4 trainer (`src/training/train_emuru_v4.py`, smoke-verified for Cloud GPU):** Same frozen `vae`, base `T5`, `vae_to_t5`, `t5_to_vae`, `sos`, and padding buffers; same `17,301,504` T5 LoRA weights (`r=16`, `alpha=16`), adding `full_line_prob=0.35`, `multi_target_prob=0.20`, `curriculum_weighted_sampling=True`, `teacher_noise=0.20`, `lr=6e-6`, `max_width_px=1792`.

8. **What training configuration produced the best result?**  
   Among completed multi-hundred-step runs, **`emuru_pilot_v3` Step 50** (`init_val_mse=0.68678 -> best_val_mse=0.57256` at Step 50, `peak_vram_allocated_mib=2837.9`, `peak_vram_reserved_mib=3052.0`) remained best overall versus `pilot_v2` and later overfit Pilot v3 steps. V4's 5-step smoke test (`train_mse` `0.83151 -> 0.75678`, `val_mse` `0.70769 -> 0.70675`, finite `grad_norm` `0.1074–0.1811`) confirmed stability for Cloud GPU `emuru_v4` execution.

9. **Did the final model outperform original Emuru?**  
   **No — not overall on the 40-prompt stress test (`eval40`).** On `eval40` using a tall/bold style reference (`"recursion on S"`, `477 px` wide for 14 chars = `34 px/char`), **Baseline Emuru** scored `overall_cer=0.7468` (`completion_rate=0.725`) versus **`pilot_v3`** `overall_cer=0.9689` (`completion_rate=0.575`) and **`pilot_v2`** `overall_cer=1.2350` (`completion_rate=0.475`). However, `pilot_v3` clearly outperformed `pilot_v2` across almost all metrics and **beat Baseline specifically on `numbers` CER (`0.7231` vs `1.2077`) and `long_prose` CER (`0.7765` vs `0.8240`)**, while matching real held-out `y_center` closer (`0.548` vs `0.545`, Baseline `0.556`). Note also that on standard fine-stroke references (`2.27 px`, Part 5 sensitivity test), both Baseline (`CER 0.1387`) and `pilot_v3` (`CER 0.1445`) remained highly readable.

10. **Did it improve actual handwriting resemblance?**  
    **Partially and conditionally.** Multi-metric visual similarity in `eval40` shows `pilot_v3` improved substantially over `pilot_v2` on every visual metric (`convnext_tiny_cosine_sim` `0.4919` vs `0.4707`, `stroke_geom_sim` `0.7501` vs `0.6801`, `slant_hist_cosine_sim` `0.9547` vs `0.9415`), though Baseline scored slightly higher overall (`convnext_tiny_cosine_sim` `0.5087`, `stroke_geom_sim` `0.8235`, `slant_hist_cosine_sim` `0.9723`) largely because Baseline had fewer collapsed/blank strips distorting stroke geometry. On clean non-collapsed lines (such as Part 5 `"Hello Omar, personal script test."` and `test_short_paragraph.png` lines 1 & 3), `pilot_v3` reproduces compact, natural Omar letterforms and stroke width (`2.69–2.87 px` vs real `3.02 px`), whereas Part 5 diagnostics proved that Emuru's pretrained in-context style copy already dominates zero-shot appearance unless `loss_start_token=0` full-line training (V4 Cloud run) internalizes writer priors into LoRA.

11. **Can it reliably generate long text?**  
    **Partially, sensitive to style-reference character width and length bounds.** When conditioned on a wide/tall style reference (`34 px/char` in `eval40`), generating `40–60+` characters hits `max_new_tokens=232` (`w=1856 px` ceiling = `MAXLEN`), clipping trailing words or collapsing into vertical tick stripes (`pilot_v3` `long_prose` completion `0.3333`, `collapse_rate=0.1667`). Wrapping long paragraphs to `max_chars <= 52` per line reduces per-line overflow, yet multi-line `test_full_page_prose` and `test_multipage_doc` still exhibited occasional stripe-collapse lines (`~3` per page) that bypassed `detect_generation_collapse`.

12. **How does it handle numbers and punctuation?**  
    - Common digits (`04`, `17`, `2026`, `22010962`, `0.05`, `450`, `593`) and basic punctuation (`.`, `,`, `:`, `?`, `!`) render legibly across many prompts — `pilot_v3` beat Baseline on `numbers` CER (`0.7231` vs `1.2077`) in `eval40`, and `test_numbers_punctuation.png` rendered `"04"`, `"22010962"`, `"0.05?"`, `"Yes!"`, `",450."` readably.
    - Rare symbols missing or underrepresented in `splits_v4` (`splits_v4` has `0` occurrences of `%`, `$`, `#`, `+`, and only `2` `?` and `3` `;`) frequently drop out or smear (`%`, `$` missing in `test_numbers_punctuation.png`; `pilot_v3` `punctuation` CER `1.5670`).

13. **Can it generate complete handwritten pages?**  
    **End-to-end pipeline: YES; visual reliability across every single line: PARTIAL.** The decoupled layout engine (`src/document_layout/page_composer.py` + `scripts/generate_handwritten_page.py`) reliably wraps arbitrary multi-paragraph text, rotates clean style references, applies blue notebook ruling / cream paper grain / A4 blank backgrounds via multiply blending, paginates smoothly across pages, and exports crisp multi-page PDFs (`1.57–5.06 MB`). However, visual inspection of `test_short_paragraph.png`, `test_numbers_punctuation.png`, `test_full_page_prose_page_001/002.png`, and `test_multipage_doc_page_001/002.png` revealed real defects: (a) rotating across 10 style references causes visible line-to-line pen-weight/contrast shifts; (b) `style_cache[1]` deterministically prefixes an `"ion"` artifact at the start of every 10th line; (c) occasional `| | |` / repeated glyph stripes pass `detect_generation_collapse`; and (d) rare punctuation (`%`, `$`) drops out.

14. **What limitations remain?**  
    1. `emuru_v4` full cloud training has not yet executed because Kaggle CLI auth (`kaggle.json`) and authenticated browser session were absent locally (`launch_kaggle_cloud.py` exit code `1`).  
    2. Autoregressive Emuru copies flaws in any style prefix (`"a Maximum-Size Subset"` triggered continuous horizontal underlines in Part 5; `"recursion on S"` caused `MAXLEN` clipping in `eval40`; `style_cache[1]` caused an `"ion"` prefix in page tests).  
    3. `detect_generation_collapse()` needs tighter autocorrelation/stripe sensitivity (`test_multipage_doc` logged `collapsed_lines: 0` despite ~3 visually striped lines per page).  
    4. Rare symbols (`%`, `$`, `+`, `#`, `=`) require explicit synthetic/verified representation or post-cloud adaptation.

15. **Is it ready for a future multi-user personalization platform?**  
    **Not yet.** Multi-user expansion must wait until: (1) private Cloud GPU `emuru_v4` training completes (`35%` full-line + `20%` multi-target + `curriculum_weighted_sampling` on `splits_v4`) and beats Baseline on `eval40`; (2) `build_clean_style_pool` selects consistent-scale references (`px/char <= 24`) without rotational pen-weight jumps; and (3) `detect_generation_collapse` reliably catches repeating tick stripes for automatic single-line resampling.

---

## 3. Part 5 Investigation Summary (Root-Cause Diagnostics)

Empirical measurements recorded in [`part5_diagnostics.json`](file:///E:/project/data/manifests/part5_diagnostics.json) and [`PART5_PERSONALIZATION_ANALYSIS.md`](file:///E:/project/docs/PART5_PERSONALIZATION_ANALYSIS.md):
- **VAE Reconstruction Audit (`N=24` held-out validation crops):** Raw de-ruled crops averaged `21.42 dB` PSNR (ink ratio `0.1150 -> 0.1008`), while V4-whitened crops rose to **`21.99 dB` PSNR** (ink ratio `0.1129 -> 0.1018`). Lifting gray paper haze stops `emuru_vae` from losing stroke crispness. Visual comparison: [`part5_vae_whitening_comparison.png`](file:///E:/project/outputs/comparisons/part5_vae_whitening_comparison.png).
- **Style-Reference Pen-Weight & Artifact Sensitivity (`4` prompts each):**
  - Clean Fine Ref (`2.27 px`, `"no instruction can store results"`): Baseline CER `0.1387` (`2.15 px`), `pilot_v3` CER `0.1445` (`2.14 px`) — sharp, readable text.
  - Thicker Medium Ref (`2.97 px`, `"a Maximum-Size Subset"`): Baseline CER `0.4855` (`2.81 px`), `pilot_v3` CER `0.3699` (`2.69 px`) — both models latched onto faint bottom baseline dashes and propagated continuous horizontal underlines across lines ([`part5_style_ref_sensitivity.png`](file:///E:/project/outputs/comparisons/part5_style_ref_sensitivity.png)).

---

## 4. Cloud GPU Priority — Benchmark, Private Bundle & Launch Instructions

### Local RTX 3060 Benchmark (`rtx3060_benchmark.json`) & 5-Step V4 Smoke Check
- **Hardware:** `NVIDIA GeForce RTX 3060 Laptop GPU` (`6,143.5 MiB` VRAM, `torch.bfloat16`, `amp_enabled=True`)
- **Model load time:** `19.19 s` | **64-sample dataloader time:** `0.541 s`
- **Training throughput (`grad_accum_steps=8`, `max_width_px=1792`):** `14.93 sec/opt_step` (`0.067 opt_steps/s`), benchmark forward/backward peak `1,759.7 MiB` allocated (`1,852.0 MiB` reserved).
- **5-step V4 smoke test (`models/experiments/_v4_smoke_check`):** Completed all `5` steps cleanly with finite `grad_norm` (`0.1074–0.1811`), `init_val_mse=0.70769 -> Step 5 val_mse=0.70675`, peak `2,846.7 MiB` allocated / `3,078.0 MiB` reserved. At `14.93 s/step`, a `500`-step V4 run would take `~124+` minutes locally plus OCR eval loops — making a Cloud GPU (`T4` / `P100` / `L4`) strongly preferable.

### Private Cloud Bundle & Auth Status
- **Bundle built & hygiene-verified:** [`personalscript_v4_private.zip`](file:///E:/project/data/cloud_bundle/personalscript_v4_private.zip) (`124.49 MiB` / `130,535,535` bytes), packaging `747` V4-whitened images, `splits_v4`, `src/`, `configs/default.yaml`, `emuru_pilot_v2/best_adapter`, `emuru_pilot_v3/best_adapter`, and `"isPrivate": true` metadata — **0 `.pdf` files, 0 credentials**.
- **Notebook ready:** [`PersonalScript_V4_Cloud_GPU_Train.ipynb`](file:///E:/project/notebooks/PersonalScript_V4_Cloud_GPU_Train.ipynb) (adaptive `bf16` on Ampere+ / `float32` on P100/T4 to avoid T5 `fp16` `NaN`, checkpoint auto-resume, cloud GPU benchmark vs RTX 3060, `emuru_v4` training, and zip export back to `E:\project`).
- **Why cloud training did not auto-launch yet:** Running `scripts\launch_kaggle_cloud.py` confirmed exit code `1` (`KAGGLE_AUTH_MISSING: C:\Users\OMAR\.kaggle\kaggle.json not found`). Per policy, no private files were uploaded and no cloud execution was fabricated.

### One-Time Cloud GPU Launch Instructions (User Action Required)
- **Option A (Automated Kaggle CLI):**
  1. Open https://www.kaggle.com/settings -> **API** -> **Create New Token** and save `kaggle.json` to `C:\Users\OMAR\.kaggle\kaggle.json`.
  2. Run: `E:\project\.venv\Scripts\python.exe E:\project\scripts\launch_kaggle_cloud.py`
- **Option B (Colab T4 / Kaggle Web UI):**
  1. Upload [`PersonalScript_V4_Cloud_GPU_Train.ipynb`](file:///E:/project/notebooks/PersonalScript_V4_Cloud_GPU_Train.ipynb) and [`personalscript_v4_private.zip`](file:///E:/project/data/cloud_bundle/personalscript_v4_private.zip) into a **private** Google Colab T4 runtime or **private** Kaggle GPU Notebook.
  2. Click **Run All**, then extract the downloaded `emuru_v4` adapter archive into `E:\project\models\experiments\emuru_v4\`.

---

## 5. Fair 40-Prompt Multi-Metric Evaluation (`eval40`)

Evaluated identically across all three checkpoints (`max_new_tokens=232`, `trocr-large-handwritten`, style ref `"recursion on S"`, `36` held-out real references in [`eval40_metrics_all_models.json`](file:///E:/project/outputs/fine_tuned/eval40/eval40_metrics_all_models.json)):

| Metric | Baseline Emuru | Pilot v2 (Merged) | Pilot v3 Step 50 (Merged) |
| :--- | ---: | ---: | ---: |
| **Overall CER** (lower better) | **0.7468** | 1.2350 | 0.9689 |
| **Overall WER** (lower better) | **1.4473** | 2.0218 | 1.9927 |
| **Completion Rate** (higher better) | **0.725** | 0.475 | 0.575 |
| **Blank Rate** (lower better) | 0.050 | 0.100 | **0.025** |
| **Collapse Rate** (lower better) | **0.075** | 0.200 | 0.200 |
| **Truncation Rate** | 0.100 | **0.075** | **0.075** |
| **Mean Latency (s/line)** | 10.732 s | 12.031 s | **10.227 s** |
| **Peak VRAM Alloc / Res (MiB)** | 1572 / 1744 | **1574 / 1670** | 1574 / 1754 |
| **ResNet-50 Cosine Sim** | **0.5627** | 0.5324 | 0.5435 |
| **ConvNeXt-Tiny Cosine Sim** | **0.5087** | 0.4707 | 0.4919 |
| **Stroke Geometry Sim (4D)** | **0.8235** | 0.6801 | 0.7501 |
| **Sobel Slant Hist Cosine Sim** | **0.9723** | 0.9415 | 0.9547 |
| **Gen Ink Ratio / Stroke px / y_ctr** | 0.0694 / **3.06** / 0.556 | 0.0320 / 2.69 / **0.548** | 0.0508 / 2.87 / **0.548** |

*(Held-out real target distribution: `real_ink_ratio=0.0903`, `real_stroke_px=3.02`, `real_y_center=0.545`.)*

### Category CER Breakdown (`eval40`)
- **`short_prose` (5):** Baseline **0.5674** | Pilot v2 0.8876 | Pilot v3 0.8427
- **`medium_prose` (5):** Baseline **0.4015** | Pilot v2 0.7044 | Pilot v3 0.4124
- **`long_prose` (6):** Baseline 0.8240 | Pilot v2 1.1341 | Pilot v3 **0.7765**
- **`numbers` (6):** Baseline 1.2077 | Pilot v2 1.2962 | Pilot v3 **0.7231**
- **`punctuation` (5):** Baseline **0.6920** | Pilot v2 1.4464 | Pilot v3 1.5670
- **`mixed_case` (5):** Baseline **0.9139** | Pilot v2 2.0041 | Pilot v3 1.0205
- **`unseen_phrases` (4):** Baseline **0.5161** | Pilot v2 1.3687 | Pilot v3 0.7512
- **`heldout_test` (4):** Baseline **0.7523** | Pilot v2 0.8991 | Pilot v3 2.8807 *(skewed by tick collapse CER 26.0 on short `"(a) for a"`)*

Visual side-by-side comparison grids: [`eval40_part1.png`](file:///E:/project/outputs/comparisons/eval40_part1.png), [`eval40_part2.png`](file:///E:/project/outputs/comparisons/eval40_part2.png), [`eval40_part3.png`](file:///E:/project/outputs/comparisons/eval40_part3.png), [`eval40_part4.png`](file:///E:/project/outputs/comparisons/eval40_part4.png).

---

## 6. Handwritten Page Generation & Automated Tests

### Generated Documents (`outputs/documents/`)
All 4 test documents generated cleanly via `scripts/generate_handwritten_page.py` using `emuru_pilot_v3\best_adapter` (`merge_lora=True`) after hardening `build_clean_style_pool` against horizontal-rule fragments:
1. **Short paragraph (`lined_notebook`):** `3` lines, `1` page — [`test_short_paragraph.png`](file:///E:/project/outputs/documents/test_short_paragraph.png), [`test_short_paragraph.pdf`](file:///E:/project/outputs/documents/test_short_paragraph.pdf) (`2.26 MB`).
2. **Full page prose (`lined_notebook`):** `23` lines, `2` pages — [`test_full_page_prose_page_001.png`](file:///E:/project/outputs/documents/test_full_page_prose_page_001.png), [`test_full_page_prose_page_002.png`](file:///E:/project/outputs/documents/test_full_page_prose_page_002.png), [`test_full_page_prose.pdf`](file:///E:/project/outputs/documents/test_full_page_prose.pdf) (`4.71 MB`).
3. **Multi-paragraph multi-page document (`cream_paper`):** `36` lines, `2` pages — [`test_multipage_doc_page_001.png`](file:///E:/project/outputs/documents/test_multipage_doc_page_001.png), [`test_multipage_doc_page_002.png`](file:///E:/project/outputs/documents/test_multipage_doc_page_002.png), [`test_multipage_doc.pdf`](file:///E:/project/outputs/documents/test_multipage_doc.pdf) (`5.06 MB`).
4. **Numbers & punctuation (`a4_blank`):** `3` lines, `1` page — [`test_numbers_punctuation.png`](file:///E:/project/outputs/documents/test_numbers_punctuation.png), [`test_numbers_punctuation.pdf`](file:///E:/project/outputs/documents/test_numbers_punctuation.pdf) (`1.57 MB`).

### Automated Verification (`pytest`)
Running `E:\project\.venv\Scripts\python.exe -m pytest E:\project\tests -v` after the final edit passed **`22 passed, 14 warnings in 13.74s`** (`0` failed, `0` skipped) across:
- [`test_preprocessing.py`](file:///E:/project/tests/test_preprocessing.py) (6 tests)
- [`test_v2_pipeline.py`](file:///E:/project/tests/test_v2_pipeline.py) (6 tests)
- [`test_v3_pipeline.py`](file:///E:/project/tests/test_v3_pipeline.py) (5 tests)
- [`test_v4_pipeline.py`](file:///E:/project/tests/test_v4_pipeline.py) (5 tests, including zero train/val/test PDF leakage, verbatim `splits_v3` test preservation, zero PDFs/credentials in cloud bundle, and `test_multipage_doc.pdf` verification)

---

## 7. Local Usage — Generating Your Own Handwritten Pages

```powershell
# Generate a ruled notebook PDF from text string (automatically selects best available adapter):
E:\project\.venv\Scripts\python.exe E:\project\scripts\generate_handwritten_page.py `
  --text "Your paragraph text here..." `
  --paper lined_notebook `
  --max_chars 52 `
  --name my_letter

# Generate from a UTF-8 file onto cream paper or blank A4:
E:\project\.venv\Scripts\python.exe E:\project\scripts\generate_handwritten_page.py `
  --text_file path\to\notes.txt `
  --paper cream_paper `
  --name my_notes
```

Paper options: `lined_notebook`, `a4_blank`, `cream_paper`. Outputs (`.png` pages + `.pdf`) are saved in `E:\project\outputs\documents\`.

---

## 8. Index of Key Deliverables

- Dataset & Splits: [`final_verified_dataset_v4.jsonl`](file:///E:/project/data/manifests/final_verified_dataset_v4.jsonl), `E:\project\data\processed\splits_v4\`, [`v4_dataset_stats.json`](file:///E:/project/data/manifests/v4_dataset_stats.json), [`v4_recovery_summary.json`](file:///E:/project/data/manifests/v4_recovery_summary.json)
- Reports: [`V4_RECOVERY_AND_REJECTION_REPORT.md`](file:///E:/project/docs/V4_RECOVERY_AND_REJECTION_REPORT.md), [`V4_DATASET_READINESS.md`](file:///E:/project/docs/V4_DATASET_READINESS.md), [`PART5_PERSONALIZATION_ANALYSIS.md`](file:///E:/project/docs/PART5_PERSONALIZATION_ANALYSIS.md), [`FINAL_PROJECT_REPORT.md`](file:///E:/project/FINAL_PROJECT_REPORT.md)
- Checkpoints & Cloud Training: [`emuru_pilot_v3/best_adapter`](file:///E:/project/models/experiments/emuru_pilot_v3/best_adapter), [`train_emuru_v4.py`](file:///E:/project/src/training/train_emuru_v4.py), [`PersonalScript_V4_Cloud_GPU_Train.ipynb`](file:///E:/project/notebooks/PersonalScript_V4_Cloud_GPU_Train.ipynb), [`personalscript_v4_private.zip`](file:///E:/project/data/cloud_bundle/personalscript_v4_private.zip)
- Evaluation & Page Pipeline: [`run_v4_comprehensive_eval.py`](file:///E:/project/scripts/run_v4_comprehensive_eval.py), [`eval40_metrics_all_models.json`](file:///E:/project/outputs/fine_tuned/eval40/eval40_metrics_all_models.json), [`line_generator.py`](file:///E:/project/src/generation/line_generator.py), [`page_composer.py`](file:///E:/project/src/document_layout/page_composer.py), [`generate_handwritten_page.py`](file:///E:/project/scripts/generate_handwritten_page.py)
