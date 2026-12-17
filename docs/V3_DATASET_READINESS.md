# V3 Combined Dataset Readiness Report

## 1. Combined Dataset Summary
- **Original verified pairs preserved:** `360` (`train=287`, `val=37`, `test=36`)
- **New180 visually verified accepted (raw):** `252`
- **Cross/internal duplicates removed:** `19`
- **New180 unique verified pairs added:** `233` (`train=+200`, `val=+33`, `test=+0`)
- **Total combined verified dataset (`final_verified_dataset_v3.jsonl`):** **593**

## 2. Final Document-Grouped Splits (`data/processed/splits_v3/`)
| Split | Total Lines | Unique Source Groups | Chars Min / Mean / Max | `>=40` Chars | With Digits | With Punctuation | Width Mean / Max (`h64`) |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| `train` | 487 | 26 | 5 / 24.9 / 61 | 50 | 41 | 144 | 776.8 / 1143 px |
| `val` | 70 | 18 | 7 / 25.1 / 62 | 11 | 9 | 26 | 796.6 / 1148 px |
| `test` (original held-out preserved verbatim) | 36 | 23 | 9 / 26.2 / 52 | 7 | 8 | 13 | 770.1 / 1046 px |
| **Combined Total** | **593** | **67** | **5 / 25.0 / 62** | **68** | **58** | **183** | **778.7 / 1148 px** |

## 3. Leakage Verification Assertions
- Cross-split `source_pdf` overlap: `0`
- Cross-split normalized text overlap: `0`
- Cross-split perceptual `dHash <= 3` overlap: `0`

## 4. Visual QA Sheet
- Rendered at `E:\project\outputs\comparisons\v3_dataset_qa.png`.
