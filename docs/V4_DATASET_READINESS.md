# V4 Final Combined Dataset Readiness Report

## 1. Combined Counts & Zero-Leakage Splits (`data/processed/splits_v4/`)
- **Original verified baseline preserved:** `593` (`train=487`, `val=70`, `test=36`)
- **Newly verified V4 pairs (raw / deduplicated):** `155` / **`154`** (`1` duplicates removed)
- **Final total verified pairs (`final_verified_dataset_v4.jsonl`):** **`747`**

| Split | Lines | Unique Source Groups | With Digits | With Punctuation | `>= 38` Chars |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `train` | 595 | 27 | 58 | 185 | 73 |
| `val` | 116 | 19 | 14 | 40 | 19 |
| `test` (held-out untouched) | 36 | 23 | 8 | 16 | 8 |

- **Leakage Checks:** `source_pdf_overlap = 0`, `dhash_le3_overlap = 0`

## 2. Diversity & Balance Statistics
- **Character length min / mean / max:** `[5, 24.8, 62]`
- **Word count min / mean / max:** `[1, 4.1, 13]`
- **Width (`h64`) min / mean / max:** `[305, 777.2, 1148]`
- **Digit counts (`0-9`):** `{"0": 10, "1": 26, "2": 33, "3": 16, "4": 7, "5": 10, "6": 8, "7": 2, "8": 5, "9": 4}`
- **Punctuation counts:** `{"\"": 9, "'": 20, "(": 25, ")": 43, ",": 88, "-": 64, ".": 33, ":": 76, ";": 3, "?": 2}`

## 3. QA Artifacts
- Background whitening QA: `E:\project\outputs\comparisons\v4_whitening_qa.png`
- Machine stats: `E:\project\data\manifests\v4_dataset_stats.json`
