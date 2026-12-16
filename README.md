# PersonalScript AI — Personalized Handwriting Generation

Single-writer personalized handwriting generation built on **Emuru** (`blowing-up-groundhogs/emuru` + `blowing-up-groundhogs/emuru_vae`, CVPR 2025, MIT license) adapted via PEFT LoRA + projection-head fine-tuning to run within a **6 GB VRAM** budget (RTX 3060 Laptop GPU).

## Key Features
- **Read-Only PDF Inventory & Deduplication** (`src/pdf_processing/`): SHA-256 file deduplication, `dHash` near-duplicate page filtering, and canonical page extraction without modifying original PDFs.
- **Curved & Straight Ruled-Line Removal** (`src/handwriting_extraction/curved_rule_remover.py`): Vectorized slice-based ridge tracking with stroke-protected vertical interpolation preserving crossing strokes, dots, and punctuation.
- **Intelligent Line Segmentation** (`src/handwriting_extraction/v2_segmenter.py`): Word-gap splitting for long lines (`<= 1150 px` at `64 px` height) while preserving reading order and non-destructive rejection categories.
- **100% Local Chunked Multi-Pass OCR & Resumable Review UI** (`src/transcription/`): Word-gap chunked `microsoft/trocr-large-handwritten` + `trocr-base` agreement scoring, equation/uncertainty flagging, and a local HTTP/HTML verification tool (`scripts/launch_review_ui.py`).
- **Document-Grouped Splits & 6 GB VRAM LoRA Training** (`src/dataset/`, `src/training/`, `src/evaluation/`): Zero-leakage `source_pdf` splits, resumable `bf16` LoRA + frozen `fp32` VAE training, and CER/WER + style evaluation against the pretrained baseline.

## Setup
```powershell
python -m venv --system-site-packages E:\project\.venv
E:\project\.venv\Scripts\pip.exe install -r requirements.txt
```
Configuration (including local cache paths under `E:\project\models\`) lives in `configs/default.yaml`.

## Usage
- Phase 1 audit: `E:\project\.venv\Scripts\python.exe scripts/run_phase1_audit.py`
- V2 curved de-ruling & segmentation: `E:\project\.venv\Scripts\python.exe scripts/run_v2_preprocessing.py`
- Chunked local OCR: `E:\project\.venv\Scripts\python.exe scripts/run_v2_ocr.py`
- Local HTML verification UI: `E:\project\.venv\Scripts\python.exe scripts/launch_review_ui.py --port 8765`
- Build splits & readiness gate: `E:\project\.venv\Scripts\python.exe scripts/build_phase4_dataset.py`
- Run LoRA pilot & evaluate: `E:\project\.venv\Scripts\python.exe scripts/run_phase4_pilot.py --steps 120`
- Run tests: `E:\project\.venv\Scripts\python.exe -m pytest tests -v`

## Documentation
- [Phase 0 Research Audit](docs/PHASE0_RESEARCH_AUDIT.md)
- [Phase 1 Dataset Audit](docs/PHASE1_DATASET_AUDIT.md)
- [Phase 4 Dataset Readiness](docs/PHASE4_DATASET_READINESS.md)
