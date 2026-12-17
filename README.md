# PersonalScript AI — Personalized Handwriting Generation

Single-writer personalized handwriting generation and multi-page document synthesis built on **Emuru** (`blowing-up-groundhogs/emuru` + `blowing-up-groundhogs/emuru_vae` + `google/byt5-small`, MIT license) adapted via T5-only PEFT LoRA (`r=16`, `alpha=16`, frozen VAE & projection/SOS heads) for **6 GB VRAM** local inference/smoke-testing and **Cloud GPU** full-scale fine-tuning.

---

## Key Capabilities

- **Read-Only PDF Audit & Global Deduplication** ([`src/pdf_processing/`](src/pdf_processing/)): Recursive SHA-256 inventory and `dHash` near-duplicate detection across raw handwritten scans and images without modifying original PDFs.
- **Curved Rule Removal, Border Stripping & Crop Recovery** ([`src/handwriting_extraction/`](src/handwriting_extraction/)):
  - Curved & straight notebook rule removal preserving crossing strokes, dots, and punctuation (`curved_rule_remover.py`, `v4_cleaner.py`).
  - Canonical page-trace recovery (`crop_recovery.py`) recovering clipped/bordered crops (`1,488` crops recovered locally; `490` via page re-segmentation).
  - Pure-white `255` background whitening improving Emuru `AutoencoderKL` reconstruction fidelity (`21.42 dB -> 21.99 dB` PSNR over `N=24` held-out samples).
- **100% Local Chunked OCR & Resumable Review UI** ([`src/transcription/`](src/transcription/)): Multi-pass `microsoft/trocr-large-handwritten` + `trocr-base` agreement scoring (`chunked_ocr.py`) and local HTTP/HTML verification UI (`review_app.py`) with Category `A`/`B`/`C` filtering and side-by-side original vs. V4 preview.
- **Zero-Leakage Document-Grouped Datasets** ([`src/dataset/`](src/dataset/)): Strict `source_pdf` grouping and `dHash` duplicate checks (`747` verified pairs in `splits_v4`: `595` train / `116` val / `36` untouched held-out test across `23` PDFs; `source_pdf_overlap = 0`).
- **Cloud GPU & 6 GB VRAM Training Pipeline** ([`src/training/`](src/training/)): Adaptive `bfloat16`/`float32` T5-only LoRA trainer (`train_emuru_v4.py`) with `35%` full-line (`loss_start_token=0`) + `20%` multi-target curriculum sampling, `teacher_noise=0.20`, gradient accumulation, checkpoint auto-resume, plus [`PersonalScript_V4_Cloud_GPU_Train.ipynb`](notebooks/PersonalScript_V4_Cloud_GPU_Train.ipynb) and private bundle builder (`scripts/prepare_cloud_bundle.py`).
- **Multi-Metric Evaluation & Page Generation** ([`src/evaluation/`](src/evaluation/), [`src/generation/`](src/generation/), [`src/document_layout/`](src/document_layout/)):
  - Fair 40-prompt benchmark across CER, WER, completion/blank/collapse/truncation rates, latency, VRAM, ResNet-50, ConvNeXt-Tiny, 4D stroke geometry, and 8-bin Sobel slant similarity (`evaluate_comprehensive.py`).
  - Decoupled handwriting line synthesis (`line_generator.py` with prose-scale `17.5–25.0 px/char` style matching and consistent single-page conditioning) + multiply-blended multi-page composition and A4 PDF export (`page_composer.py` supporting `lined_notebook`, `cream_paper`, and `a4_blank`).

---

## Project Structure

```text
E:\project\
├── configs/default.yaml              # Paths, caches, model repos & seeds
├── docs/                             # Phase audits, V3/V4 readiness, Part 5 analysis
├── notebooks/                        # Private Cloud GPU training notebook (Kaggle/Colab)
├── scripts/                          # End-to-end CLI runners (mining, review, eval, PDF gen)
├── src/
│   ├── dataset/                      # Zero-leakage splitting
│   ├── document_layout/              # Paper canvas, multiply ink blending, ReportLab PDF export
│   ├── evaluation/                   # Fair baseline vs LoRA CER/WER + style similarity
│   ├── generation/                   # Merged-LoRA line generator & clean style pool filtering
│   ├── handwriting_extraction/       # Curved de-ruling, V4 whitening, crop recovery
│   ├── models/                       # MIT-adapted Emuru wrapper (transformers 5.x compatible)
│   ├── pdf_processing/               # Read-only PDF inventory & deduplication
│   ├── training/                     # Pilot v1–v3 & V4 Cloud/local LoRA trainers
│   ├── transcription/                # Local chunked TrOCR & HTML verification web app
│   └── utils/                        # Config, cache routing, seed, logging
├── tests/                            # Automated unit & pipeline hygiene tests (22 tests)
└── FINAL_PROJECT_REPORT.md           # Full verified report, visual QA & Cloud GPU status
```

---

## Setup

```powershell
python -m venv --system-site-packages E:\project\.venv
E:\project\.venv\Scripts\pip.exe install -r requirements.txt
```

All Hugging Face and Torch caches route strictly to `E:\project\models\` via `configs/default.yaml` and `configure_environment()`.

---

## Current Results Summary (`eval40` Benchmark & Hardware)

| Model | Overall CER | Overall WER | Completion | Numbers CER | Long Prose CER | ConvNeXt-Tiny Sim | Stroke Geom Sim |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline Emuru** | **0.7468** | **1.4473** | **0.725** | 1.2077 | 0.8240 | **0.5087** | **0.8235** |
| **Pilot v2 (Merged)** | 1.2350 | 2.0218 | 0.475 | 1.2962 | 1.1341 | 0.4707 | 0.6801 |
| **Pilot v3 Step 50 (Merged)** | 0.9689 | 1.9927 | 0.575 | **0.7231** | **0.7765** | 0.4919 | 0.7501 |

- **Current Verdict:** **PARTIAL** — Full data recovery (`747` verified pairs), Part 5 diagnostics, 5-step V4 smoke test, decoupled multi-page PDF generation (including the 2-page notebook essay test with `0` collapsed lines after style-scale locking), and all `22` automated tests pass. Full `emuru_v4` Cloud GPU training awaits one-time Kaggle/Colab user authentication.
- **RTX 3060 Benchmark (`6,143.5 MiB` VRAM, `bfloat16`, `grad_accum_steps=8`):** `14.93 sec/opt_step`, `1,759.7 MiB` forward/backward peak (`2,846.7 MiB` smoke-test peak).

---

## Key Commands

### Generate Handwritten Pages & Multi-Page PDFs
```powershell
# From text string onto lined notebook paper
E:\project\.venv\Scripts\python.exe scripts/generate_handwritten_page.py `
  --text "PersonalScript AI writes natural handwritten pages on ruled paper." `
  --paper lined_notebook --max_chars 48 --name sample_note

# From a UTF-8 text file onto cream paper or blank A4
E:\project\.venv\Scripts\python.exe scripts/generate_handwritten_page.py `
  --text_file path\to\essay.txt --paper cream_paper --max_chars 48 --name my_essay
```
Outputs (`.png` pages and `.pdf`) are saved under `outputs/documents/`.

### Data Curation, Verification & Evaluation
- Data recovery, quality filtering & local TrOCR mining: `E:\project\.venv\Scripts\python.exe scripts/run_v4_data_mining_and_recovery.py`
- Local HTML verification interface: `E:\project\.venv\Scripts\python.exe scripts/launch_review_ui.py --port 8765`
- Build zero-leakage `splits_v4`: `E:\project\.venv\Scripts\python.exe scripts/build_v4_final_dataset.py`
- Part 5 VAE whitening & style sensitivity diagnostics: `E:\project\.venv\Scripts\python.exe scripts/run_part5_diagnostics.py`
- 40-prompt multi-metric evaluation: `E:\project\.venv\Scripts\python.exe scripts/run_v4_comprehensive_eval.py`
- Full automated test suite (`22 passed`): `E:\project\.venv\Scripts\python.exe -m pytest tests -v`

### Cloud GPU Training (`emuru_v4`)
1. Build the private, PDF-free, credential-free cloud bundle:
   ```powershell
   E:\project\.venv\Scripts\python.exe scripts/prepare_cloud_bundle.py
   ```
2. **Option A (Kaggle CLI):** Place `kaggle.json` in `%USERPROFILE%\.kaggle\kaggle.json` and run:
   ```powershell
   E:\project\.venv\Scripts\python.exe scripts/launch_kaggle_cloud.py
   ```
   **Option B (Colab T4 / Kaggle Web UI):** Upload `notebooks/PersonalScript_V4_Cloud_GPU_Train.ipynb` and `data/cloud_bundle/personalscript_v4_private.zip` into a **private** GPU runtime and Run All.

---

## Privacy & Repository Hygiene

Original PDFs (`E:\pdfs`), extracted handwriting crops (`data/`), model weights/caches (`models/`), generated documents/comparisons (`outputs/`), logs (`logs/`), `.zip` archives, and API credentials (`kaggle.json`, `.env`) are **strictly excluded** via `.gitignore` and never committed to Git.

---

## Documentation

- [Final Project Report](FINAL_PROJECT_REPORT.md)
- [Part 5 Personalization Analysis](docs/PART5_PERSONALIZATION_ANALYSIS.md)
- [V4 Recovery & Rejection Report](docs/V4_RECOVERY_AND_REJECTION_REPORT.md)
- [V4 Dataset Readiness](docs/V4_DATASET_READINESS.md)
- [V3 180-Image Integration Report](docs/V3_NEW180_INTEGRATION_REPORT.md)
- [Phase 4 Pilot Report](docs/PHASE4_PILOT_REPORT.md)
- [Phase 1 Dataset Audit](docs/PHASE1_DATASET_AUDIT.md)
- [Phase 0 Research Audit](docs/PHASE0_RESEARCH_AUDIT.md)
