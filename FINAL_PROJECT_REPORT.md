# PersonalScript AI — Final Project Report (`emuru_pilot_v3`)

## Executive Quality Gate Verdict: **PARTIAL**

**Evidence-based conclusion:** Integrating the 180 newly supplied scans yielded **233 unique, visually verified handwriting–transcription pairs** (bringing the combined zero-leakage dataset to **593 verified pairs**). Using the frozen pretrained `Emuru` architecture with T5-only LoRA (`r=16, alpha=32`) and multi-target long-line continuation canvases, **`emuru_pilot_v3` (`best_step=50`) improved overall CER (`0.1908` vs `0.1969`), overall WER (`0.9245` vs `0.9528`), held-out test CER (`0.1310` vs `0.1905`), punctuation CER (`0.1566` vs `0.2048`), mixed-case CER (`0.1720` vs `0.1935`), and long-prose CER (`0.0988` vs `0.1047`) over the Original Pretrained Emuru**, while maintaining **`100%` completion** and **`0%` collapse** on the 16-prompt evaluation benchmark.

However, the quality gate is **PARTIAL** (not PASS) for three strict technical reasons observed directly in metrics and visual sheets:
1. **Early Checkpoint Ceiling Due to Exposure-Bias Overfitting:** Although teacher-forced validation MSE fell steadily from `0.68678` (Step 0) to `0.57256` (Step 450), autoregressive decoding degraded after Step 50 (`preview_cer` rose from `0.1775` at Step 50 to `0.4024–1.9053` across Steps 100–500 with `0.25–0.50` collapse on digits/punctuation). Consequently, checkpoint selection chose `step_050`, yielding only modest personalization adaptation beyond Emuru's strong zero-shot style conditioning.
2. **Visual Handwriting Similarity Remains Virtually Tied to Zero-Shot Conditioning:** On ResNet-50 cosine similarity vs. all `36` real held-out Omar lines, Pilot v3 (`0.6207`), Pilot v2 (`0.6263`), and Original Emuru (`0.6236`) are essentially tied, as are 4D stroke-geometry distribution scores (`0.5880` vs `0.5931`). Visually, much of the stylistic match comes from supplying a clean, unboxed style crop (`no instruction can store results`).
3. **Numeric Fragility Remains Unsolved:** Pilot v3 scored `0.4741` CER on the `numbers` category (worse than Baseline `0.4052` and Pilot v2 `0.3707`), truncating early after `"Page"` on `numbers_2` (`"Page 18 has 250 lines and 12 sections."`) and producing faint digits on `numbers_1`.

---

## Direct Answers to the 8 Required Project Questions

### 1. How many of the 180 new images were usable?
- **Discovered:** `180` RGB `.jpg` scans in `E:\pdfs\new\` (`new_1.jpg`–`new_180.jpg`, `1983–3395 × 1964–3592 px`; identical to companion `E:\pdfs\new.pdf` and `E:\pdfs\new.zip`).
- **Orientation & Deduplication:** `24` landscape scans were rotated upright (`12 × 90° CCW`, `12 × 270° CCW / 90° CW`), `6` visual-QA orientation fixes were applied (`new_24`, `new_29`, `new_73`, `new_94`, `new_95`, `new_165`), `0` cross-duplicates vs. the existing `380` canonical pages were found, and `2` internal duplicate pages were removed (`new_135.jpg`, `new_154.jpg`), leaving **`178` canonical unique new handwritten pages**.
- **Line Extraction:** `16,990` total crops segmented -> **`6,780` clean `candidate_line` crops** extracted and locally OCR'd.
- **Visual Verification:** Out of the top **`500` visually audited candidate lines** (`v3_verify_sheets/sheet_001..025.png`), **`252` were pixel-verified and accepted** (`248` strictly rejected: `154` border/clipping segmentation issues, `42` equations, `29` uncertain, `17` unreadable, `4` diagrams, `1` printed template, `1` duplicate).
- **Net New Usable Pairs Added After Cross-Dataset Deduplication:** **`233` unique new verified pairs** (`19` exact-text / perceptual `dHash <= 3` duplicates removed). The remaining **`6,280` unreviewed OCR candidates** are preserved in `data/manifests/v3_new180_review_queue.jsonl` for optional expansion via the local HTML verification UI.

### 2. How many total verified training pairs do we have?
- **`593` total visually verified handwriting–transcription pairs** saved in `data/manifests/final_verified_dataset_v3.jsonl` (`360` original pairs preserved read-only + `233` deduplicated pairs from the 180 new scans):
  - **Train (`splits_v3/train.jsonl`):** **`487` lines** across `26` disjoint source groups (`5–61` chars, mean `24.9`; `50` lines `>= 40` chars; `41` with digits; `144` with punctuation)
  - **Validation (`splits_v3/val.jsonl`):** **`70` lines** across `18` disjoint source groups (`7–62` chars, mean `25.1`; `11` lines `>= 40` chars)
  - **Held-out Test (`splits_v3/test.jsonl`):** **`36` lines** across `23` disjoint original PDFs — **kept 100% verbatim and untouched** (`9–52` chars, mean `26.2`)
  - **Leakage Verification:** Cross-split `source_pdf` overlap = **`0`**, normalized text overlap = **`0`**, perceptual `dHash <= 3` overlap = **`0`**.

### 3. What exactly was trained and what remained frozen?
- **Pretrained Model Used:** Official `blowing-up-groundhogs/emuru` (`769` tensors verified with `0` missing / `0` unexpected) + `blowing-up-groundhogs/emuru_vae` (`AutoencoderKL`) + `google/byt5-small` tokenizer, loaded read-only from `E:\project\models\hf_cache`. Nothing was trained from scratch.
- **Trainable Parameters Only (`17,301,504` / `737,239,156` = `2.347%`):**
  - T5-only PEFT LoRA adapters (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules=["q", "k", "v", "o", "wi", "wo"]`).
- **Strictly Frozen Components (`97.653%`):**
  - Pretrained `AutoencoderKL` (`vae`)
  - Original T5 encoder & decoder base weights
  - Latent projection & special token heads: `vae_to_t5`, `t5_to_vae`, `sos`, `padding_token`, and `padding_token_threshold` (`0` trainable parameters verified programmatically before and after reload).

### 4. Did Pilot v3 outperform the original pretrained Emuru?
- **On clean prose, mixed case, punctuation, and held-out Omar sentences: YES, modestly:**
  - Overall CER: **`0.1908`** vs `0.1969` (Original Emuru) and `0.1908` (Pilot v2)
  - Overall WER: **`0.9245`** vs `0.9528` (Original Emuru) and `1.0094` (Pilot v2)
  - Held-out test CER / WER: **`0.1310 / 0.5625`** vs Original `0.1905 / 0.8125` and Pilot v2 `0.1667 / 0.6875`
  - Punctuation CER: **`0.1566`** vs Original `0.2048` and Pilot v2 `0.2410`
  - Mixed-case CER: **`0.1720`** vs Original `0.1935` and Pilot v2 `0.2043`
- **On numbers and inference latency: NO:**
  - Numbers CER degraded to **`0.4741`** vs Original `0.4052` and Pilot v2 `0.3707`.
  - Unmerged PEFT LoRA inference was ~2.1× slower (`16.66 s/line` vs `7.75 s/line`), though still within `1,762 MiB` reserved VRAM.

### 5. Does it genuinely reproduce my handwriting?
- **Partially and visually plausibly, but mostly driven by zero-shot style conditioning rather than deep LoRA adaptation.** When conditioned on a crisp unboxed sample of Omar's handwriting (`"no instruction can store results"`), Emuru already produces an upright, thin-stroke print-script hand closely matching Omar's letterforms. Pilot v3 (`step_050`) sharpens consistency on held-out Omar vocabulary and punctuation (`"Wait: is this really written by hand? Yes!"` CER `0.071` vs Original `0.167`, `"heldout_test_3"` CER `0.135` vs `0.231`), whereas later checkpoints (Steps 100–500) could not stabilize deeper style transfer without exposure-bias collapse.

### 6. Can it reliably generate long text, numbers, and punctuation?
- **Long English prose (`40–60` chars): YES** — `long_prose` achieved **`0.0988` CER** (`100%` completion, `0%` collapse across all 3 long prompts).
- **Punctuation & Mixed Case: MOSTLY YES** — `punctuation` (`0.1566` CER) and `mixed_case` (`0.1720` CER) completed cleanly without runaway stripes, though `AI` occasionally rendered close to `A`.
- **Numbers / Equations: NO** — `numbers` (`0.4741` CER) remains unreliable (`numbers_2`: `"Page 18 has 250 lines and 12 sections."` truncated cleanly at `"Page"` -> `w=152 px`; `numbers_1`: faint digits).

### 7. What are the remaining limitations?
1. **Exposure-Bias Divergence Past Step ~50–100:** Teacher-forced continuation MSE decreases monotonically (`0.687 -> 0.573`), but free-running autoregressive generation drifts into repeated loop tokens (`0`/`C`/`|`) on digits/punctuation after step 50.
2. **Numeric Data Scarcity & Equation Exclusion:** Because complex equations were excluded from prose training (only `41/487` train lines contain digits), digits remain under-represented and brittle.
3. **High Style-Reference Sensitivity:** Any stray vertical margin bar or hand-drawn box (`"the system is [unstable]"`) in the style prompt triggers immediate blank or box-stripe collapse even in the pretrained Emuru baseline.
4. **Inference Latency & Unmerged Adapter:** Unmerged PEFT wrapper adds per-token forward overhead (~16.7 s/line vs 7.7 s/line); calling `merge_and_unload()` before export can eliminate adapter dispatch overhead.
5. **Evaluation Metric Limitations:** Local `TrOCR-large` frequently inserts spurious `.` or splits long words at chunk boundaries (`"perso . nal"`, `"prepa . ration"`), inflating WER (`~0.92`) on visually legible lines; ImageNet-trained `ResNet-50` reflects ink/canvas contrast as much as personal slant/letter shapes.

### 8. Is the model ready for full-page handwriting generation?
- **Ready for controlled single-line / paragraph English prose prototyping only — NOT ready for unconstrained arbitrary full-page generation** (particularly pages mixing prose with numbers, math expressions, or long numeric identifiers). Full-page document synthesis (Phase 6) should be deferred until numeric robustness and deeper non-collapsing style adaptation are addressed—or wrapped around strict prose-only prompts with post-generation OCR/collapse validation.

---

## Integration & Dataset Tables

### New 180 Images Funnel (`E:\pdfs\new\`)
| Stage | Count | Notes |
| :--- | ---: | :--- |
| Discovered `.jpg` scans in `E:\pdfs\new` | 180 | 1983–3395 × 1964–3592 px; 0 EXIF orientation tags |
| Oriented upright (`24` landscape + `1` inverted portrait fix) | 25 rotated / 180 checked | Verified via `v3_new180_orientation_qa.png` & `v3_new180_all_pages_p1..3.png` |
| Cross-duplicates vs. existing `380` pages | 0 | Checked with 64-bit `dHash <= 4` |
| Internal duplicates removed | 2 | `new_135.jpg` (`dHash=8` vs `new_134`), `new_154.jpg` (`dHash=5` vs `new_153`) |
| **Canonical unique new pages processed** | **178** | Contiguous block provenance `new_batch_b01`..`b18` |
| Total line/region crops segmented | 16,990 | Curved-rule removal + outer vertical border stripping |
| Clean `candidate_line` crops saved | 6,780 | 5,946 via word-gap split (`<= 1150 px` at `h64`) |
| Local `TrOCR-large` OCR processed | 6,780 | Conf `P10 / P50 / P90`: `0.1671 / 0.3682 / 0.6604` |
| Dual-OCR (`large` + `base`) cross-checked | 4,305 | Prose candidates (`979.3 s` total GPU OCR) |
| Visually audited (Sheets `001..025`, `500` lines) | 500 | Zero auto-acceptance |
| Rejected during audit | 248 | `bad_segmentation: 154`, `equation: 42`, `uncertain: 29`, `unreadable: 17`, `diagram: 4`, `non_english: 1`, `duplicate: 1` |
| **Accepted new verified pairs (raw / deduplicated)** | **252 / 233** | 19 text/`dHash <= 3` duplicates removed vs. existing 360 |
| Remaining in local HTML review queue | 6,280 | Saved at `data/manifests/v3_new180_review_queue.jsonl` |

### Combined Leakage-Free Splits (`data/processed/splits_v3/`)
| Split | Total Lines | Disjoint Groups | Chars Min/Mean/Max | `>=40` Chars | With Digits | With Punctuation | Width Mean/Max (`h64`) |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| `train` | 487 | 26 | 5 / 24.9 / 61 | 50 | 41 | 144 | 776.8 / 1143 px |
| `val` | 70 | 18 | 7 / 25.1 / 62 | 11 | 9 | 26 | 796.6 / 1148 px |
| `test` (original untouched) | 36 | 23 | 9 / 26.2 / 52 | 7 | 8 | 13 | 770.1 / 1046 px |
| **Combined Total** | **593** | **67** | **5 / 25.0 / 62** | **68** | **58** | **183** | **778.7 / 1148 px** |

---

## `emuru_pilot_v3` Training Curve & Checkpoint Selection
- **Run duration / hardware:** `500` steps (`8,330.7 s`), `grad_accum=8`, `lr=1e-5` (50-step warmup, cosine decay), `max_width_px=1792`, `paired_ratio=100%`, `multi_target_ratio=10.27%`, peak VRAM **`2,837.9 MiB` allocated / `3,052.0 MiB` reserved** (on 6 GB RTX 3060 Laptop GPU).

| Step | LR | Train MSE | Val MSE | Preview CER | Collapse Rate | Selection Notes |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 0 | — | — | 0.68678 | — | — | Pretrained baseline init |
| **50** | `1.0e-5` | 0.72889 | 0.67929 | **0.1775** | **0.00** | **Selected `best_adapter`** (crisp on all 4 preview types) |
| 100 | `9.7e-6` | 0.73753 | 0.64286 | 0.5089 | 0.25 | `[numbers]` entered `c`-loop runaway |
| 150 | `8.8e-6` | 0.81196 | 0.61454 | 0.5680 | 0.25 | `[numbers]` runaway |
| 200 | `7.5e-6` | 0.80531 | 0.59768 | 0.4024 | 0.25 | `[punct]` stripe collapse |
| 250 | `5.9e-6` | 0.71935 | 0.58513 | 0.7456 | 0.50 | `[numbers]` + `[punct]` collapsed |
| 300 | `4.1e-6` | 0.66773 | 0.58053 | 0.7101 | 0.25 | `[punct]` stripe collapse; digits weak |
| 350 | `2.5e-6` | 0.60455 | 0.57637 | 0.4734 | 0.25 | `[punct]` stripe collapse; `[short]` softened |
| 400 | `1.2e-6` | 0.71468 | 0.57297 | 1.3195 | 0.25 | Decoder hallucination on `[numbers]` |
| 450 | `3.0e-7` | 0.75952 | **0.57256** | 1.9053 | 0.25 | `[short]` degraded; `[punct]` collapsed |
| 500 | `0.0` | 0.64119 | 0.57307 | 0.8225 | 0.25 | `[short]` faded; `[punct]` collapsed |

---

## Fair 3-Way Evaluation Results (16 Prompts, 6 Categories)
Shared crisp style reference: `CamScanner_27-02-2026_13_27_p001_L010_P1` (`"no instruction can store results"`, `w=652 px`), `max_new_tokens=224`.

### Overall Summary
| Metric | Original Emuru | Pilot v2 (`step_100`) | Pilot v3 (`best_step=50`) |
| :--- | ---: | ---: | ---: |
| **Overall CER** (TrOCR-large, lower better) | 0.1969 | **0.1908** | **0.1908** |
| **Overall WER** (TrOCR-large, lower better) | 0.9528 | 1.0094 | **0.9245** |
| **Completion Rate** | 100.0% | 100.0% | 100.0% |
| **Blank / Stripe / Collapse Rate** | 0.0% | 0.0% | 0.0% |
| **Mean Latency / Line** | **7.746 s** | 17.486 s | 16.655 s |
| **Peak VRAM (Alloc / Res MiB)** | **1,543.7 / 1,688.0** | 1,611.1 / 1,762.0 | 1,611.1 / 1,762.0 |
| **ResNet-50 Cosine Sim** (vs. 36 held-out lines) | 0.6236 | **0.6263** | 0.6207 |
| **4D Stroke Geometry Sim** (vs. 36 real lines) | **0.5931** | 0.5539 | 0.5880 |

### Category Breakdown (CER / WER)
| Category (Count) | Original Emuru (CER / WER) | Pilot v2 (CER / WER) | Pilot v3 (CER / WER) |
| :--- | :---: | :---: | :---: |
| `short_prose` (3) | **0.1215 / 1.0000** | **0.1215 / 1.0000** | **0.1215 / 1.0000** |
| `long_prose` (3, 40–60 chars) | 0.1047 / 0.9091 | **0.0930 / 0.8636** | 0.0988 / **0.8636** |
| `numbers` (3) | 0.4052 / **0.8000** | **0.3707** / 0.9600 | 0.4741 / 0.8800 |
| `punctuation` (2) | 0.2048 / **1.2143** | 0.2410 / 1.5000 | **0.1566 / 1.2143** |
| `mixed_case` (2) | 0.1935 / **1.1429** | 0.2043 / 1.2143 | **0.1720 / 1.1429** |
| `heldout_test` (3) | 0.1905 / 0.8125 | 0.1667 / 0.6875 | **0.1310 / 0.5625** |

---

## Root-Cause Diagnosis & Smallest Recommended Corrective Experiment
- **Root Cause:** Continuous MSE teacher-forcing with `teacher_noise=0.1` lets a 17.3M-param rank-16 LoRA slightly shift T5's autoregressive latent manifold by Step 100–200 so cumulative prediction error on under-represented tokens (digits `0–9`, punctuation `?`, `!`, `:`) crosses `padding_token_threshold` prematurely (`numbers_2`) or traps the decoder in a self-reinforcing blank/stroke loop.
- **Smallest Next Corrective Experiment:**
  1. Add **60–80 clean numeric + punctuation verified lines** (e.g., list headers, dates, scores, colon sentences) from `data/manifests/v3_new180_review_queue.jsonl` via `scripts/launch_review_ui.py` without adding dense multi-line fractions.
  2. Increase `teacher_noise` from `0.10` -> **`0.22`**, reduce LoRA capacity/LR slightly (`r=8, lora_alpha=16, lr=5e-6`), and evaluate whether higher latent input noise bridges the train–inference exposure-bias gap past Step 150.
  3. Merge the verified adapter with `merge_and_unload()` at inference time to recover Baseline `~7.7 s/line` speed.

---

## Verification & Deliverables Checklist
- **Pre-training smoke & reload equivalence check:** Passed (`scripts/verify_v3_pretrain.py`, `2,916 MiB` peak reserved VRAM).
- **Fresh final checkpoint reload test:** Passed (`outputs/fine_tuned/emuru_pilot_v3/reload_verification.png`, width `1032 px`).
- **Unit test suite:** `E:\project\.venv\Scripts\python.exe -m pytest E:\project\tests -v` — **17 / 17 passed** (`17.84 s`).

### Saved Deliverables
- New180 inventory & orientation QA: `E:\project\data\manifests\v3_new180_inventory.json`, `E:\project\outputs\comparisons\v3_new180_orientation_qa.png`
- Preprocessing & OCR manifests: `E:\project\data\manifests\v3_new180_ocr.jsonl`, `E:\project\data\manifests\v3_new180_ocr_summary.json`, `E:\project\outputs\comparisons\v3_new180_derule_qa.png`
- Verified dataset & review queue: `E:\project\data\manifests\v3_new180_verified.jsonl`, `E:\project\data\manifests\v3_new180_review_queue.jsonl`, `E:\project\docs\V3_NEW180_INTEGRATION_REPORT.md`
- Final combined manifest & document-grouped splits: `E:\project\data\manifests\final_verified_dataset_v3.jsonl`, `E:\project\data\processed\splits_v3\{train,val,test}.jsonl`, `E:\project\docs\V3_DATASET_READINESS.md`, `E:\project\outputs\comparisons\v3_dataset_qa.png`
- Pilot v3 checkpoint, config & logs: `E:\project\models\experiments\emuru_pilot_v3\best_adapter\`, `E:\project\models\experiments\emuru_pilot_v3\train_config.json`, `E:\project\models\experiments\emuru_pilot_v3\metrics.jsonl`, `E:\project\models\experiments\emuru_pilot_v3\training_summary.json`
- Fair 3-way evaluation & comparisons: `E:\project\outputs\fine_tuned\emuru_pilot_v3\eval_metrics_all_models.json`, `E:\project\outputs\comparisons\baseline_vs_pilot_v2_vs_pilot_v3.png`, `E:\project\outputs\comparisons\baseline_vs_pilot_v2_vs_pilot_v3_part1.png`, `E:\project\outputs\comparisons\baseline_vs_pilot_v2_vs_pilot_v3_part2.png`, `E:\project\outputs\fine_tuned\emuru_pilot_v3\reload_verification.png`
- Final report: `E:\project\FINAL_PROJECT_REPORT.md`
