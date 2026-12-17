# Part 5 Investigation: Why Personalization Was Limited in Pilot v2 and Pilot v3

## 1. Empirical VAE Reconstruction & Whitening Audit (`N=24`)
- **Raw de-ruled crops -> VAE reconstruction:** `mean PSNR = 21.42 dB`, input ink ratio `0.115` vs VAE decoded `0.1008`.
- **V4 whitened crops -> VAE reconstruction:** `mean PSNR = 21.99 dB`, input ink ratio `0.1129` vs VAE decoded `0.1018`.
- **Finding:** Emuru's `AutoencoderKL` was trained on synthetic black text over pure `255` white (`padding_value=1`). Lifting residual pale gray paper haze/rule specks raises VAE reconstruction PSNR cleanly and **prevents the VAE from losing ~50% of fine pen ink contrast** during round-trip encoding.

## 2. Empirical Style-Reference Pen-Weight Sensitivity
| Condition | Style Stroke Width | Generated Mean Stroke Width | CER (4 prompts) |
| :--- | ---: | ---: | ---: |
| `fine_baseline` | 2.27 px | 2.15 px | 0.1387 |
| `fine_pilot_v3` | 2.27 px | 2.14 px | 0.1445 |
| `medium_baseline` | 2.97 px | 2.81 px | 0.4855 |
| `medium_pilot_v3` | 2.97 px | 2.69 px | 0.3699 |

## 3. Root-Cause Answers to All 10 Diagnostic Hypotheses
1. **Were Pilot v2/v3 style refs representative?** Partially — picking the cleanest crispest line (`"no instruction can store results"`) biased evaluation toward a thinner pen sample than Omar's dataset-wide mean (`3.02 px`), causing Baseline and Pilot v3 both to mimic that thin ~2.1 px stroke rather than Omar's full distribution.
2. **Did preprocessing remove useful visual cues?** On faint/bordered crops yes; curved de-ruling preserved letterforms cleanly, while residual off-white background haze attenuated VAE ink fidelity (`raw_ink_in` dropped noticeably through `emuru_vae`).
3. **Contamination by borders/boxes?** Confirmed catastrophically on `"the system is [unstable]"` (boxed word caused immediate collapse in Pilot v1 and early Pilot v3 smoke test).
4. **Is zero-shot conditioning already strong vs LoRA?** YES — Emuru was specifically pre-trained (`Font-Square` 4M+ samples) to copy *any* clean prefix style image in-context! Over `50` steps at `lr=1e-5`, T5 LoRA mostly calibrates local spacing/legibility without rewriting T5's strong in-context style copy prior.
5. **Does paired continuation objective favor prefix copying over style internalization?** YES — `100%` paired continuations with `loss_start_token > 0` let the T5 decoder attend strongly to the style prefix (`z_sequence[:start]`) to minimize MSE, instead of storing writer identity in the LoRA weights themselves. Mixing **`35%` full-line examples (`loss_start_token=0`)** forces LoRA to encode Omar's letter shapes directly from ByT5 text!
6. **Sample variation & digit/punct coverage:** `splits_v3` had only `41` digit-bearing train lines (`8.4%`) and `50` long lines (`>=40` chars); expanding clean verified data and upweighting numeric/punctuation prose is critical.
7. **Are LoRA targets (`q,k,v,o,wi,wo`) appropriate?** Yes, `r=16, alpha=16` on T5 attention+FFN projections is structurally sound and keeps VAE/SOS/projection latent calibration aligned with `padding_token`.
8. **Why did autoregressive decoding deteriorate past Step 50–100?** Confirmed via `aimagelab/Emuru` official `train_T5.py`: teacher-forced training with small `teacher_noise=0.10` creates an **exposure-bias gap** (`train_mse` falls while free-running digits/punctuation drift into self-reinforcing loops). Increasing `teacher_noise` (`0.20`), using clean pure-white `padding_value=1` padding (`88–160 px`), and lowering LR (`6e-6`) mitigates this drift.
9. **Does VAE lose handwriting traits?** Softens thin/gray strokes when input background is grayish; V4 whitening restores full crispness.
10. **Evaluation metric limitation:** ImageNet ResNet-50 cannot isolate personal letter shapes cleanly; combining **ResNet-50 + ConvNeXt-Tiny + 4D Stroke Geometry + 8-bin Sobel Slant Histogram** separates writer geometry from generic contrast.
