"""Step 4: Build final V4 whitened dataset, diversity distributions, and strictly zero-leakage splits_v4."""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset.split_dataset import normalize_text_key
from src.handwriting_extraction.v4_cleaner import clean_and_whiten_line_v4, resize_h64_preserve
from src.pdf_processing.inventory import compute_dhash, hamming_distance
from src.utils.config import load_config


def _whiten_records(records: List[Dict[str, Any]], clean_dir: Path) -> List[Dict[str, Any]]:
    """Create non-destructive clean white-paper copies in clean_dir while preserving orig_image."""
    clean_dir.mkdir(parents=True, exist_ok=True)
    out: List[Dict[str, Any]] = []
    for r in records:
        rc = dict(r)
        orig_p = Path(rc["image"])
        if not orig_p.exists():
            continue
        rc.setdefault("orig_image", str(orig_p))
        dst = clean_dir / f"{rc['id']}.png"
        g = np.asarray(Image.open(orig_p).convert("L"), dtype=np.uint8)
        whitened, cmeta = clean_and_whiten_line_v4(g)
        h64_im = resize_h64_preserve(whitened, target_height=64)
        h64_im.save(dst, format="PNG")
        rc["image"] = str(dst)
        rc["width_h64"] = int(h64_im.width)
        rc["v4_clean_meta"] = cmeta
        out.append(rc)
    return out


def deduplicate_v4_records(
    existing_records: List[Dict[str, Any]],
    new_records: List[Dict[str, Any]],
    dhash_thresh: int = 3,
) -> Tuple[List[Dict[str, Any]], int]:
    """Remove perceptual image duplicates (dHash <= 3) and identical text+dHash<=6 collisions."""
    seen_hashes: List[Tuple[int, str]] = []
    for r in existing_records:
        p = Path(r["image"])
        if p.exists():
            seen_hashes.append((compute_dhash(Image.open(p)), normalize_text_key(r["text"])))

    kept: List[Dict[str, Any]] = []
    removed = 0
    for r in new_records:
        tkey = normalize_text_key(r["text"])
        p = Path(r["image"])
        if not tkey or not p.exists():
            removed += 1
            continue
        dh = compute_dhash(Image.open(p))
        # Exact perceptual duplicate (<= 3) or identical text with similar crop (<= 6) -> duplicate
        is_dup = any(
            hamming_distance(dh, sh) <= dhash_thresh or (st == tkey and hamming_distance(dh, sh) <= 6)
            for sh, st in seen_hashes
        )
        if is_dup:
            removed += 1
            continue
        seen_hashes.append((dh, tkey))
        kept.append(r)
    return kept, removed


def main() -> None:
    cfg = load_config()
    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    v3_sp = Path(cfg["paths"]["processed_dir"]) / "splits_v3"
    v4_sp = Path(cfg["paths"]["processed_dir"]) / "splits_v4"
    v4_clean_dir = Path(cfg["paths"]["processed_dir"]) / "v4_clean" / "lines_h64"
    v4_sp.mkdir(parents=True, exist_ok=True)

    # Read-only load of existing 593 splits_v3 records
    orig_train = [json.loads(l) for l in (v3_sp / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    orig_val = [json.loads(l) for l in (v3_sp / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    orig_test = [json.loads(l) for l in (v3_sp / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    test_pdfs = {r["source_pdf"] for r in orig_test}
    val_pdfs = {r["source_pdf"] for r in orig_val}
    train_pdfs = {r["source_pdf"] for r in orig_train}

    # Newly audited V4 records (if file exists)
    v4_ver_path = manifests_dir / "v4_new_verified.jsonl"
    new_raw: List[Dict[str, Any]] = []
    if v4_ver_path.exists():
        decs = [json.loads(l) for l in v4_ver_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        new_raw = [
            d
            for d in decs
            if d.get("status") == "verified"
            and d.get("verified") is True
            and d.get("text")
            and d.get("source_pdf") not in test_pdfs
        ]

    orig_all = orig_train + orig_val + orig_test
    new_clean, dups_removed = deduplicate_v4_records(orig_all, new_raw, dhash_thresh=3)

    # Whiten train & val non-destructively into data/processed/v4_clean/lines_h64 (test stays verbatim!)
    w_orig_train = _whiten_records(orig_train, v4_clean_dir)
    w_orig_val = _whiten_records(orig_val, v4_clean_dir)
    w_new = _whiten_records(new_clean, v4_clean_dir)

    # Split new records strictly by source_pdf (keep existing train/val PDF assignments intact!)
    new_train: List[Dict[str, Any]] = []
    new_val: List[Dict[str, Any]] = []
    unseen_groups: Dict[str, List[Dict[str, Any]]] = {}

    for r in w_new:
        spdf = r["source_pdf"]
        if spdf in test_pdfs:
            continue
        elif spdf in val_pdfs:
            new_val.append(r)
        elif spdf in train_pdfs:
            new_train.append(r)
        else:
            unseen_groups.setdefault(spdf, []).append(r)

    if unseen_groups:
        rng = random.Random(cfg["seed"])
        grp_keys = sorted(unseen_groups.keys())
        rng.shuffle(grp_keys)
        target_new_val = max(1, int(round(0.10 * sum(len(v) for v in unseen_groups.values()))))
        val_acc = 0
        for g in sorted(grp_keys, key=lambda k: len(unseen_groups[k])):
            if val_acc < target_new_val and len(unseen_groups[g]) <= max(target_new_val + 12, 35):
                new_val.extend(unseen_groups[g])
                val_acc += len(unseen_groups[g])
            else:
                new_train.extend(unseen_groups[g])

    final_splits = {
        "train": w_orig_train + new_train,
        "val": w_orig_val + new_val,
        "test": list(orig_test),  # Strictly untouched 36 held-out records!
    }

    # Strict zero-leakage assertions (source_pdf AND perceptual dHash <= 3)
    s_pdfs = {k: {r["source_pdf"] for r in v} for k, v in final_splits.items()}
    pdf_leak = len(s_pdfs["train"] & s_pdfs["val"]) + len(s_pdfs["train"] & s_pdfs["test"]) + len(s_pdfs["val"] & s_pdfs["test"])

    hashes: Dict[str, List[int]] = {
        k: [compute_dhash(Image.open(r["image"])) for r in v if Path(r["image"]).exists()]
        for k, v in final_splits.items()
    }
    img_leak = 0
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        for ha in hashes[a]:
            if any(hamming_distance(ha, hb) <= 3 for hb in hashes[b]):
                img_leak += 1

    if pdf_leak or img_leak:
        raise AssertionError(f"Leakage detected in splits_v4! pdf_leak={pdf_leak}, img_leak={img_leak}")

    for name, rows in final_splits.items():
        (v4_sp / f"{name}.jsonl").write_text("\n".join(json.dumps(x) for x in rows) + "\n", encoding="utf-8")

    all_final = final_splits["train"] + final_splits["val"] + final_splits["test"]
    (manifests_dir / "final_verified_dataset_v4.jsonl").write_text(
        "\n".join(json.dumps(x) for x in all_final) + "\n", encoding="utf-8"
    )

    # Diversity & balance statistics
    char_freq: Counter[str] = Counter()
    digit_freq: Counter[str] = Counter()
    punct_freq: Counter[str] = Counter()
    word_counts: List[int] = []
    char_lens: List[int] = []
    widths: List[int] = []
    for r in all_final:
        t = r["text"]
        char_lens.append(len(t))
        word_counts.append(len(t.split()))
        widths.append(int(r.get("width_h64", 0)))
        for c in t:
            char_freq[c] += 1
            if c.isdigit():
                digit_freq[c] += 1
            if c in ".,?!:;\"'-()":
                punct_freq[c] += 1

    stats = {
        "total_verified": len(all_final),
        "orig_preserved": len(orig_all),
        "new_v4_raw_accepted": len(new_raw),
        "duplicates_removed": dups_removed,
        "new_v4_unique_added": len(w_new),
        "splits": {
            k: {
                "count": len(v),
                "unique_source_pdfs": len({x["source_pdf"] for x in v}),
                "with_digits": sum(any(c.isdigit() for c in x["text"]) for x in v),
                "with_punctuation": sum(any(c in ".,?!:;\"'-()" for c in x["text"]) for x in v),
                "long_ge_38c": sum(len(x["text"]) >= 38 for x in v),
            }
            for k, v in final_splits.items()
        },
        "leakage": {"source_pdf_overlap": pdf_leak, "dhash_le3_overlap": img_leak},
        "char_len_min_mean_max": [min(char_lens), round(float(np.mean(char_lens)), 1), max(char_lens)],
        "word_count_min_mean_max": [min(word_counts), round(float(np.mean(word_counts)), 1), max(word_counts)],
        "width_h64_min_mean_max": [min(widths), round(float(np.mean(widths)), 1), max(widths)],
        "digit_frequency": dict(sorted(digit_freq.items())),
        "punctuation_frequency": dict(sorted(punct_freq.items())),
        "top_25_chars": dict(char_freq.most_common(25)),
    }
    (manifests_dir / "v4_dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    # Render whitening QA collage
    qa_w_path = Path(cfg["paths"]["outputs_dir"]) / "comparisons" / "v4_whitening_qa.png"
    sample_w = [r for r in final_splits["train"] if r.get("orig_image") and Path(r["orig_image"]).exists()]
    picks_w = sample_w[:: max(1, len(sample_w) // 10)][:10]
    if picks_w:
        cw = Image.new("RGB", (1300, 34 + 148 * len(picks_w)), "white")
        dr = ImageDraw.Draw(cw)
        ft = ImageFont.load_default()
        dr.text((10, 8), "V4 Background Whitening & Border Cleanup QA (Orig De-Ruled vs V4 Whitened)", fill="black", font=ft)
        for i, r in enumerate(picks_w):
            y = 32 + i * 148
            oim = Image.open(r["orig_image"]).convert("RGB")
            cim = Image.open(r["image"]).convert("RGB")
            dr.text((10, y), f"[{i+1}] {r['id']} | TEXT: {r['text']}", fill="navy", font=ft)
            dr.text((10, y + 16), "ORIG:", fill="darkred", font=ft)
            cw.paste(oim.crop((0, 0, min(oim.width, 1210), 64)), (60, y + 14))
            dr.text((10, y + 82), "V4:", fill="darkgreen", font=ft)
            cw.paste(cim.crop((0, 0, min(cim.width, 1210), 64)), (60, y + 80))
            dr.line([(0, y + 146), (1300, y + 146)], fill=(215, 215, 215), width=1)
        qa_w_path.parent.mkdir(parents=True, exist_ok=True)
        cw.save(qa_w_path)

    # Readiness report
    md = f"""# V4 Final Combined Dataset Readiness Report

## 1. Combined Counts & Zero-Leakage Splits (`data/processed/splits_v4/`)
- **Original verified baseline preserved:** `{len(orig_all)}` (`train={len(orig_train)}`, `val={len(orig_val)}`, `test={len(orig_test)}`)
- **Newly verified V4 pairs (raw / deduplicated):** `{len(new_raw)}` / **`{len(w_new)}`** (`{dups_removed}` duplicates removed)
- **Final total verified pairs (`final_verified_dataset_v4.jsonl`):** **`{stats['total_verified']}`**

| Split | Lines | Unique Source Groups | With Digits | With Punctuation | `>= 38` Chars |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `train` | {stats['splits']['train']['count']} | {stats['splits']['train']['unique_source_pdfs']} | {stats['splits']['train']['with_digits']} | {stats['splits']['train']['with_punctuation']} | {stats['splits']['train']['long_ge_38c']} |
| `val` | {stats['splits']['val']['count']} | {stats['splits']['val']['unique_source_pdfs']} | {stats['splits']['val']['with_digits']} | {stats['splits']['val']['with_punctuation']} | {stats['splits']['val']['long_ge_38c']} |
| `test` (held-out untouched) | {stats['splits']['test']['count']} | {stats['splits']['test']['unique_source_pdfs']} | {stats['splits']['test']['with_digits']} | {stats['splits']['test']['with_punctuation']} | {stats['splits']['test']['long_ge_38c']} |

- **Leakage Checks:** `source_pdf_overlap = {pdf_leak}`, `dhash_le3_overlap = {img_leak}`

## 2. Diversity & Balance Statistics
- **Character length min / mean / max:** `{stats['char_len_min_mean_max']}`
- **Word count min / mean / max:** `{stats['word_count_min_mean_max']}`
- **Width (`h64`) min / mean / max:** `{stats['width_h64_min_mean_max']}`
- **Digit counts (`0-9`):** `{json.dumps(stats['digit_frequency'])}`
- **Punctuation counts:** `{json.dumps(stats['punctuation_frequency'])}`

## 3. QA Artifacts
- Background whitening QA: `{qa_w_path}`
- Machine stats: `{manifests_dir / 'v4_dataset_stats.json'}`
"""
    (Path(cfg["paths"]["project_root"]) / "docs" / "V4_DATASET_READINESS.md").write_text(md, encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
