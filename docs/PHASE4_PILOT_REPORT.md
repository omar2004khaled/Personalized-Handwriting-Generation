# Phase 4 Small-Scale Emuru LoRA Pilot Report

## 1. Pilot Training Summary (`emuru_pilot_v1`)
- **Dataset:** `287` train / `37` val / `36` held-out test verified lines
- **Pretrained baseline preserved:** Loaded read-only from `E:\project\models\hf_cache`
- **Optimizer steps:** `120` (`grad_accum=8`, `lr=5e-5`, cosine schedule)
- **Elapsed time:** `1773.4 s`
- **Step 0 Val MSE:** `0.6102` -> **Best Val MSE:** `0.52537`
- **Peak VRAM allocated / reserved:** `1753.8 MiB` / `1836.0 MiB`

## 2. Objective Evaluation: Pretrained Baseline vs. Pilot LoRA (`10` Prompts)
| Metric | Pretrained Baseline | Pilot LoRA (`best_adapter`) |
| :--- | ---: | ---: |
| **CER** (TrOCR-large, lower is better) | 0.9716 | 0.9739 |
| **WER** (TrOCR-large, lower is better) | 1.0000 | 1.0000 |
| **Visual Similarity** (ResNet-50 cosine vs. `20` held-out real lines) | 0.2580 | 0.2578 |

> **Similarity Metric Limitation:** Uses ImageNet-pretrained ResNet-50 embeddings rather than a dedicated forensic writer-ID model; measures coarse visual/stroke similarity and background cleanliness.

## 3. Per-Prompt Comparison
| Tag | Target | Baseline OCR | Baseline CER | Pilot OCR | Pilot CER |
| :--- | :--- | :--- | ---: | :--- | ---: |
| `short_prose` | Hello Omar, personal script test. | 1961 62 | 0.970 | 1961 62 | 0.970 |
| `medium_prose` | Natural handwriting preserves personal slant and spacing. | 1961 62 | 0.983 | 1961 62 | 0.983 |
| `long_prose` | Careful data preparation prevents noisy training targets. | 1961 62 | 0.983 | 1961 62 | 0.983 |
| `punctuation` | Wait: is this really written by hand? Yes! | 1961 62 | 0.976 | 1961 62 | 0.976 |
| `numbers` | Sheet 4, Question 2: 0.4 x 0.5 = 0.20 | 1940somann | 0.919 | 1961 62 | 0.946 |
| `unseen_tech` | Autoregressive transformers decode latent visual slices. | 1961 62 | 0.982 | 1961 62 | 0.982 |
| `mixed_case` | PersonalScript AI builds Verified Datasets locally. | 1961 62 | 0.980 | 1961 62 | 0.980 |
| `everyday` | Please review the summary before starting training. | 1961 62 | 0.980 | 1961 62 | 0.980 |
| `heldout_test_1` | Cumulative history | 1961 62 | 0.944 | 1961 62 | 0.944 |
| `heldout_test_2` | with the first token | 1961 62 | 0.950 | 1961 62 | 0.950 |

## 4. Visual Comparison Sheet
- Saved at `E:\project\outputs\comparisons\pilot_vs_baseline_unseen.png`.
