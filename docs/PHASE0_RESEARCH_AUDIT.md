# Phase 0 — Technical Research Audit & Model Selection

## 1. Objective & Hardware Constraints
- **Objective:** Personalize a pretrained text-to-handwriting model using a single writer's offline scanned notebook PDFs (`E:\pdfs`) to generate arbitrary English text, paragraphs, and multi-page documents faithfully reproducing the writer's handwriting style.
- **Target Hardware:**
  - GPU: NVIDIA GeForce RTX 3060 Laptop GPU — **6,144 MiB (6.44 GB reported) VRAM**, `bf16` natively supported (`torch.cuda.is_bf16_supported() == True`).
  - CPU / RAM: Intel Core i7-12700H, 32 GB system RAM, Windows 11.
  - Runtime verified: Python 3.13.5, PyTorch `2.11.0+cu128`, `transformers 5.8.1`, `accelerate 1.13.0`, `bitsandbytes`.
  - Disk budget: All caches (`HF_HOME`, `TORCH_HOME`, `.venv`) routed to `E:\project` (~326 GB free; `C:` has ~21.8 GB free).

---

## 2. Candidate Architecture Audit

| Model | Venue / Year | Repo & Code Status | Pretrained Weights | Training Dataset | Generation Granularity | Style Conditioning vs. Fine-Tuning | License | Windows + 6 GB VRAM Feasibility |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Emuru** (`aimagelab/Emuru-autoregressive-text-img`) | CVPR 2025 | Official PyTorch + `Accelerate` (`train_T5.py`, `train_vae.py`) | Public & ungated on HF: `blowing-up-groundhogs/emuru` (2.88 GB `model.safetensors`) + `emuru_vae` (55.9 MB) | `font-square-v2` (synthetic multi-font/handwriting-like corpus, zero-shot evaluated on IAM) | **Variable-width full text lines** (64 px height, arbitrary width via autoregressive latent slices) | Zero-shot style prompt + **continuous latent MSE training loss**; supports direct single-writer **PEFT LoRA** fine-tuning on T5-large + projection heads | **MIT** | **High** (T5-large in `bf16` + frozen 56 MB VAE + LoRA + grad checkpointing + `batch_size=1`) |
| **DiffusionPen** (`koninik/DiffusionPen`) | ECCV 2024 | Official PyTorch (`train.py`, `style_encoder_train.py`, `unet.py`) | Public on HF: `konnik/DiffusionPen` (`ckpt.pt` 680 MB, `ema_ckpt.pt` 680 MB, style encoders ~11 MB) + SD v1.5 VAE | IAM Words + GNHK (word crops) | **Isolated words** (`64×256`); paragraphs assembled by stitching words | 5-shot MobileNetV2 metric+classification style encoder + UNet fine-tuning | **MIT** | **Medium** (Viable as fallback, ~170M UNet + Canine-C, but word-level stitching loses natural inter-word baseline & spacing) |
| **DiffBrush** (`dailenson/DiffBrush`) | ICCV 2025 | Official repo (`generate.py` only) | Google Drive / Baidu link in README | IAM / RIMES / CASIA | Full text lines (SD 1.5 VAE + UNet) | Zero-shot / multi-writer; **training scripts are NOT released** in the repository | **MIT** | **Low** (No official training code; multi-GPU `nccl` `torchrun` inference script; relies on SD 1.5 VAE) |
| **One-DM** (`dailenson/One-DM`) | ECCV 2024 | Official PyTorch (`train.py`, `train_finetune.py`) | Google Drive / Baidu Netdisk | IAM64 (words) | **Isolated words** (`64×64` / word crops) | Multi-writer style-enhanced high-freq encoder + `SupConLoss` + HTR recognizer loss (`train_finetune.py` uses `nccl` multi-GPU DDP) | **MIT** | **Low–Medium** (Word-level only; built for PyTorch 1.13 + Linux `nccl`; `SupConLoss` requires multi-writer batches) |
| **DiffInk** (`awei669/DiffInk`) | ICLR 2026 | Official PyTorch (`InkVAE`, `InkDiT`) | Google Drive / Baidu Cloud | CASIA-OLHWDB, IAM-OnDB | **Online pen trajectories** $(x, y, \text{pen-up})$ | Online stroke trajectory fine-tuning | **MIT** (with research-only note in README comments) | **Infeasible for task** (Requires online time-series pen coordinates, whereas `E:\pdfs` contains offline scanned images) |
| **VATr++** (`aimagelab/VATr`) | TPAMI 2024 | Official PyTorch + HF `blowing-up-groundhogs/vatrpp` | Public on HF (`vatrpp`) | IAM Words | **Isolated words** (32 px height) | Hybrid CNN-Transformer GAN; adversarial training | **MIT** | **Low–Medium** (Word-level GAN; adversarial discriminator is unstable on single-writer fine-tuning) |

---

## 3. Model Selection & Technical Justification

### Primary Choice: **Emuru** (`blowing-up-groundhogs/emuru` + `blowing-up-groundhogs/emuru_vae`)
1. **True Full-Line Generation Without Word-Box Stitching:** Emuru generates continuous, variable-length text lines at height `64 px` autoregressively (`8×8` latent slices along width). Unlike word-level models (DiffusionPen, One-DM, VATr++), Emuru naturally models inter-word spacing, baseline drift across a line, and phrase rhythm—critical for Omar's handwriting identity across multi-line paragraphs.
2. **Universal Byte-Level Character Coverage (`google/byt5-small`):** Omar's scanned sheets contain mixed prose, numbers, hyphens, colons, parentheses, slashes, and mathematical notation. Word-level IAM models with fixed character vocabularies drop or fail on out-of-vocabulary symbols; ByT5 encodes arbitrary UTF-8 bytes.
3. **Strong Zero-Shot Baseline + Clean Single-Writer Fine-Tuning Objective:**
   - Zero-shot on IAM Lines (CVPR 2025 Table 2), Emuru achieves **1.87 HWD** (best among VATr++ 2.38, One-DM 2.83, DiffPen 2.13), though zero-shot $\Delta\text{CER}=0.14$ due to domain shift from synthetic fonts to real handwriting.
   - Its training loss is pure **continuous latent MSE** (`F.mse_loss(t5_to_vae(logits[:, :-1]), z_sequence)` with `teacher_noise=0.1`). Unlike GANs (VATr++) or contrastive multi-writer losses (One-DM `SupConLoss`), MSE fine-tuning works cleanly on **a single writer (`writer_001`)** without mode collapse or needing negative writers!
4. **Why Style Conditioning Alone Is Not Enough (And How We Personalize):**
   - Zero-shot conditioning on one style line often drifts toward the synthetic pretraining prior over long generations or misses fine letterform habits (e.g. Omar's distinct `a`, `t`, `y`, `g`, loop shapes, and upright-to-slightly-varied slant).
   - **Personalization Strategy:** Keep the pretrained `emuru_vae` frozen (preserving latent geometry), freeze T5 base weights, and apply **PEFT LoRA** (`r=16, alpha=32` on attention + MLP projections `q, k, v, o, wi, wo`) plus unfreezing the lightweight projection/SOS adapters (`vae_to_t5`, `t5_to_vae`, `sos`). This adapts both the style-following mechanism and the writer's glyph/spacing prior while preserving general English readability and preventing catastrophic forgetting.
5. **Licensing & Ecosystem:** MIT license on both GitHub code and Hugging Face checkpoints; native PyTorch 2.x + Hugging Face `transformers` + `diffusers` + `accelerate` + `peft`.

### Runner-Up / Fallback: **DiffusionPen** (`konnik/DiffusionPen`)
- Retained as the documented fallback if Emuru's frozen VAE loses critical stroke detail on Omar's handwriting or if Emuru fine-tuning fails to converge cleanly within 6 GB VRAM.
- Trade-off: Word-level (`64×256`) requiring word-by-word generation and synthetic line assembly.

---

## 4. Hardware Feasibility & Theoretical 6 GB VRAM Budget (Emuru LoRA)
On RTX 3060 Laptop (6,144 MiB total VRAM, WDDM Windows overhead ~300–500 MiB):
- **Frozen `emuru_vae` (fp32):** ~55.9 MB weights (~14M params). Used only in `torch.no_grad()` to encode/decode lines (`batch_size=1`, `64×W` image -> negligible activations < 150 MB).
- **`T5-large` (~738M params) in `bf16`:** ~1.48 GB weights.
- **LoRA adapters (`r=16`, ~12–16M trainable params) + `vae_to_t5`/`t5_to_vae`/`sos` in fp32:** ~60 MB weights + ~60 MB gradients.
- **Optimizer states (`AdamW8bit` or fp32 `AdamW` on ~15M trainable params only):** ~30–120 MB (vs. >5.8 GB if full-finetuning 738M params!).
- **Activations (`batch_size=1`, sequence length ≤ 192 latent slices + gradient checkpointing):** ~0.4–0.9 GB.
- **Projected Peak Allocated VRAM:** **~2.3 – 3.5 GB** (well inside 6.0 GB budget).
- *This theoretical budget is empirically tested with a 5-step worst-case smoke test in Phase 3 (`scripts/verify_baseline_and_vram.py`).*
