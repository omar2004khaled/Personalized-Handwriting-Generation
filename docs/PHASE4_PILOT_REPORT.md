# Phase 4 Small-Scale Emuru LoRA Pilot Report

## 0. Pilot v1 (`emuru_pilot_v1`) — Failed Collapse & Root-Cause Diagnosis
- **What happened:** Validation MSE decreased (`0.6102` -> `0.52537`), **yet** both Baseline and Pilot v1 collapsed to blank `8 px` outputs (`baseline_cer = 0.9716`, `pilot_cer = 0.9739`) on `outputs/comparisons/pilot_vs_baseline_unseen.png`.
- **Root causes identified via visual inspection:**
  1. `val_records[0]` (`"the system is unstable"`) had ~160 px left and ~200 px trailing white/rule-dot margin, triggering Emuru's `padding_token_threshold` immediately at token 0.
  2. In v1 training, `max_width_px = 1408` caused most paired canvases (`mean 772.5 + 772.5 > 1408`) to fall back to single-line `[line | 96 px white pad]` examples, while unfreezing `vae_to_t5`/`t5_to_vae` at `lr=5e-5` drifted output latents relative to frozen `padding_token`.
- **Fixes applied in Pilot v2 (`emuru_pilot_v2`):** Component-based `tight_trim_line_image` on all style images, frozen `vae_to_t5`/`t5_to_vae`/`sos` (T5-only LoRA at `lr=2e-05`), `max_width_px=1664` ensuring true paired continuations (`paired_ratio=100.00%`), and masked MSE computed strictly on target continuation tokens.

## 1. Pilot Training Summary (`emuru_pilot_v2`)
- **Dataset:** `287` train / `37` val / `36` held-out test verified lines
- **Pretrained baseline preserved:** Loaded read-only from `E:\project\models\hf_cache`
- **Optimizer steps:** `100` (`grad_accum=8`, `lr=2e-05`, cosine schedule, `paired_ratio=100.00%`)
- **Elapsed time:** `1216.2 s`
- **Step 0 Val MSE:** `0.65606` -> **Best Val MSE:** `0.62417`
- **Peak VRAM allocated / reserved:** `1760.6 MiB` / `1868.0 MiB`

## 2. Objective Evaluation: Pretrained Baseline vs. Pilot LoRA (`10` Prompts)
- **Style Reference:** `CV_sheet1_22010962_p001_L005_P1` (`CV_sheet1_22010962.pdf` p.1): `"1] a) Smoothing Filter "Weighted toward the center""`

| Metric | Pretrained Baseline | Pilot LoRA (`emuru_pilot_v2`) |
| :--- | ---: | ---: |
| **CER** (TrOCR-large, lower is better) | 0.4739 | 0.5284 |
| **WER** (TrOCR-large, lower is better) | 0.9836 | 1.1475 |
| **Visual Similarity** (ResNet-50 cosine vs. `20` held-out real lines) | 0.4910 | 0.4685 |

> **Similarity Metric Limitation:** Uses ImageNet-pretrained ResNet-50 embeddings rather than a dedicated forensic writer-ID model; measures coarse visual/stroke similarity and background cleanliness.

## 3. Per-Prompt Comparison
| Tag | Target | Baseline OCR | Baseline CER | Pilot OCR | Pilot CER |
| :--- | :--- | :--- | ---: | :--- | ---: |
| `short_prose` | Hello Omar, personal script test. | Halls mer , personal script test . | 0.182 | Malls over personal script test . | 0.242 |
| `medium_prose` | Natural handwriting preserves personal slant and spacing. | natural handuring preserves . personal start and spacing . | 0.158 | Natural handicering reserves . reresomal alarmstand and spacing . | 0.316 |
| `long_prose` | Careful data preparation prevents noisy training targets. | careful data preparation presents manards making trainmen transomotive . | 0.474 | Carmful data presentation summarize 1940s per centrimatory 0 0 0 0 0 0 | 0.719 |
| `punctuation` | Wait: is this really written by hand? Yes! | smart : illness themselves unconstitutional . munition by hand ? | 1.000 | # # # # 1961 62 . 0 0 0 0 0 0 | 0.833 |
| `numbers` | Sheet 4, Question 2: 0.4 x 0.5 = 0.20 | Sheet : | 0.811 | Sheet # | 0.838 |
| `unseen_tech` | Autoregressive transformers decode latent visual slices. | mutaregressive transfarmers decade . interest-nissumed diseases . | 0.411 | subgressive transformers decade . tartment , visual allies . | 0.304 |
| `mixed_case` | PersonalScript AI builds Verified Datasets locally. | PersonedScript bulbs verified . Doutheastern locally . | 0.353 | PRESONDECRIP # BUSINESS here tried . Government 0 0 0 0 0 States | 1.039 |
| `everyday` | Please review the summary before starting training. | favour . unless the successors better 1907 08 | 0.765 | Please review the summers before stromasonry | 0.294 |
| `heldout_test_1` | Cumulative history | Gumulative history . | 0.167 | Commulative history . | 0.222 |
| `heldout_test_2` | with the first token | with the first taken . | 0.150 | with the first taken | 0.050 |

## 4. Visual Comparison Sheet
- Saved at `E:\project\outputs\comparisons\pilot_v2_vs_baseline_unseen.png`.
