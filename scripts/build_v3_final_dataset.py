"""Step 4: Combine original 360 verified pairs with newly verified v3 pairs and build leakage-free splits_v3."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset.split_dataset import normalize_text_key
from src.pdf_processing.inventory import compute_dhash, hamming_distance
from src.utils.config import load_config


def deduplicate_new_against_existing(
    existing_records: List[Dict[str, Any]],
    new_records: List[Dict[str, Any]],
    dhash_thresh: int = 3,
) -> Tuple[List[Dict[str, Any]], int]:
    """Keep only new records that are unique wrt both existing dataset and earlier new records."""
    seen_texts: Set[str] = {normalize_text_key(r["text"]) for r in existing_records}
    seen_hashes: List[int] = []
    for r in existing_records:
        p = Path(r["image"])
        if p.exists():
            seen_hashes.append(compute_dhash(Image.open(p)))

    kept: List[Dict[str, Any]] = []
    removed = 0
    for r in new_records:
        tkey = normalize_text_key(r["text"])
        if not tkey or tkey in seen_texts:
            removed += 1
            continue
        p = Path(r["image"])
        dh = compute_dhash(Image.open(p)) if p.exists() else None
        if dh is not None and any(hamming_distance(dh, h) <= dhash_thresh for h in seen_hashes):
            removed += 1
            continue
        seen_texts.add(tkey)
        if dh is not None:
            seen_hashes.append(dh)
        kept.append(r)
    return kept, removed


def split_new_blocks(
    new_records: List[Dict[str, Any]],
    seed: int = 42,
    val_ratio: float = 0.12,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split newly verified contiguous document blocks strictly by source_pdf into (new_train, new_val)."""
    by_block: Dict[str, List[Dict[str, Any]]] = {}
    for r in new_records:
        by_block.setdefault(r["source_pdf"], []).append(r)

    blocks = sorted(by_block.keys())
    rng = random.Random(seed)
    rng.shuffle(blocks)

    target_val = max(10, int(round(len(new_records) * val_ratio)))
    val_blocks: Set[str] = set()
    val_count = 0
    # Prefer blocks of reasonable size so val gets >= 2 distinct blocks around ~12%
    for b in sorted(blocks, key=lambda k: len(by_block[k])):
        if len(val_blocks) < 2 or val_count < target_val:
            if val_count + len(by_block[b]) <= max(target_val + 15, int(0.22 * len(new_records))):
                val_blocks.add(b)
                val_count += len(by_block[b])

    new_val: List[Dict[str, Any]] = []
    new_train: List[Dict[str, Any]] = []
    for b in blocks:
        if b in val_blocks:
            new_val.extend(by_block[b])
        else:
            new_train.extend(by_block[b])
    return new_train, new_val


def assert_zero_leakage(splits: Dict[str, List[Dict[str, Any]]], dhash_thresh: int = 3) -> Dict[str, int]:
    """Assert zero source_pdf, normalized-text, and near-duplicate dHash leakage across splits."""
    pdf_sets = {k: {r["source_pdf"] for r in v} for k, v in splits.items()}
    txt_sets = {k: {normalize_text_key(r["text"]) for r in v} for k, v in splits.items()}

    pdf_overlap = (
        len(pdf_sets["train"] & pdf_sets["val"])
        + len(pdf_sets["train"] & pdf_sets["test"])
        + len(pdf_sets["val"] & pdf_sets["test"])
    )
    txt_overlap = (
        len(txt_sets["train"] & txt_sets["val"])
        + len(txt_sets["train"] & txt_sets["test"])
        + len(txt_sets["val"] & txt_sets["test"])
    )

    hashes: Dict[str, List[int]] = {}
    for k, rows in splits.items():
        hashes[k] = [compute_dhash(Image.open(r["image"])) for r in rows if Path(r["image"]).exists()]

    img_overlap = 0
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        for ha in hashes[a]:
            if any(hamming_distance(ha, hb) <= dhash_thresh for hb in hashes[b]):
                img_overlap += 1

    if pdf_overlap or txt_overlap or img_overlap:
        raise AssertionError(
            f"Dataset leakage detected! pdf_overlap={pdf_overlap}, txt_overlap={txt_overlap}, img_overlap={img_overlap}"
        )
    return {"pdf_overlap": pdf_overlap, "text_overlap": txt_overlap, "dhash_overlap": img_overlap}


def make_v3_dataset_qa_collage(
    old_sample: List[Dict[str, Any]],
    new_accepted: List[Dict[str, Any]],
    new_rejected: List[Dict[str, Any]],
    out_path: Path,
) -> None:
    """Render side-by-side examples of original accepted, new180 accepted, and new180 rejected items."""
    rows = (
        [("ORIG_ACCEPTED", r) for r in old_sample[:4]]
        + [("NEW180_ACCEPTED", r) for r in new_accepted[:: max(1, len(new_accepted) // 8)][:8]]
        + [("NEW180_REJECTED", r) for r in new_rejected[:: max(1, len(new_rejected) // 4)][:4]]
    )
    if not rows:
        return
    canvas = Image.new("RGB", (1240, 34 + 98 * len(rows)), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((10, 8), "V3 Final Combined Dataset QA: Original Verified vs New180 Verified vs New180 Rejected", fill="black", font=font)
    for i, (tag, r) in enumerate(rows):
        y = 32 + i * 98
        img_p = r.get("image") or ""
        if img_p and Path(img_p).exists():
            im = Image.open(img_p).convert("RGB")
            canvas.paste(im.crop((0, 0, min(im.width, 1200), 64)), (12, y + 4))
        color = (0, 110, 30) if "ACCEPTED" in tag else (180, 20, 20)
        reason = f"reason={r.get('reject_reason', '')}" if "REJECTED" in tag else f"verified_by={r.get('verified_by', '')}"
        txt = r.get("text", "") if "ACCEPTED" in tag else r.get("text_ocr", "")
        draw.text(
            (12, y + 70),
            f"[{tag}] {r.get('id', '')} | {r.get('source_pdf', '')} p{r.get('page', '')} | {reason}\nTEXT: {txt[:115]}",
            fill=color,
            font=font,
        )
        draw.line([(0, y + 97), (1240, y + 97)], fill=(220, 220, 220), width=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    cfg = load_config()
    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    old_splits_dir = Path(cfg["paths"]["processed_dir"]) / "splits"
    v3_splits_dir = Path(cfg["paths"]["processed_dir"]) / "splits_v3"
    v3_splits_dir.mkdir(parents=True, exist_ok=True)

    # Read-only load of original 360 split pairs
    orig_train = [json.loads(l) for l in (old_splits_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    orig_val = [json.loads(l) for l in (old_splits_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    orig_test = [json.loads(l) for l in (old_splits_dir / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    orig_all = orig_train + orig_val + orig_test

    # Load new180 verification decisions
    v3_ver_path = manifests_dir / "v3_new180_verified.jsonl"
    if not v3_ver_path.exists():
        raise FileNotFoundError(f"Missing {v3_ver_path}. Complete visual verification first.")
    decisions = [json.loads(l) for l in v3_ver_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    new_acc_raw = [d for d in decisions if d.get("status") == "verified" and d.get("verified") is True and d.get("text")]
    new_rejected = [d for d in decisions if d.get("status") == "rejected"]

    new_acc_clean, dups_removed = deduplicate_new_against_existing(orig_all, new_acc_raw, dhash_thresh=3)
    new_train, new_val = split_new_blocks(new_acc_clean, seed=cfg["seed"], val_ratio=0.12)

    final_splits = {
        "train": orig_train + new_train,
        "val": orig_val + new_val,
        "test": list(orig_test),  # Held-out test preserved verbatim!
    }
    leakage = assert_zero_leakage(final_splits, dhash_thresh=3)

    for name, rows in final_splits.items():
        (v3_splits_dir / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(x) for x in rows) + "\n",
            encoding="utf-8",
        )

    all_final = final_splits["train"] + final_splits["val"] + final_splits["test"]
    (manifests_dir / "final_verified_dataset_v3.jsonl").write_text(
        "\n".join(json.dumps(x) for x in all_final) + "\n",
        encoding="utf-8",
    )

    qa_path = Path(cfg["paths"]["outputs_dir"]) / "comparisons" / "v3_dataset_qa.png"
    make_v3_dataset_qa_collage(orig_train, new_acc_clean, new_rejected, qa_path)

    def _stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        lens = [len(r["text"]) for r in rows]
        ws = [r.get("width_h64", 0) for r in rows]
        return {
            "count": len(rows),
            "pdfs": len({r["source_pdf"] for r in rows}),
            "len_min": min(lens),
            "len_mean": round(float(np.mean(lens)), 1),
            "len_max": max(lens),
            "ge40c": sum(l >= 40 for l in lens),
            "digits": sum(any(c.isdigit() for c in r["text"]) for r in rows),
            "punct": sum(any(c in ".,?!:;-\"'" for c in r["text"]) for r in rows),
            "w_mean": round(float(np.mean(ws)), 1),
            "w_max": max(ws),
        }

    st_train = _stats(final_splits["train"])
    st_val = _stats(final_splits["val"])
    st_test = _stats(final_splits["test"])
    st_all = _stats(all_final)

    report_path = Path(cfg["paths"]["project_root"]) / "docs" / "V3_DATASET_READINESS.md"
    md = f"""# V3 Combined Dataset Readiness Report

## 1. Combined Dataset Summary
- **Original verified pairs preserved:** `{len(orig_all)}` (`train={len(orig_train)}`, `val={len(orig_val)}`, `test={len(orig_test)}`)
- **New180 visually verified accepted (raw):** `{len(new_acc_raw)}`
- **Cross/internal duplicates removed:** `{dups_removed}`
- **New180 unique verified pairs added:** `{len(new_acc_clean)}` (`train=+{len(new_train)}`, `val=+{len(new_val)}`, `test=+0`)
- **Total combined verified dataset (`final_verified_dataset_v3.jsonl`):** **{st_all['count']}**

## 2. Final Document-Grouped Splits (`data/processed/splits_v3/`)
| Split | Total Lines | Unique Source Groups | Chars Min / Mean / Max | `>=40` Chars | With Digits | With Punctuation | Width Mean / Max (`h64`) |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| `train` | {st_train['count']} | {st_train['pdfs']} | {st_train['len_min']} / {st_train['len_mean']} / {st_train['len_max']} | {st_train['ge40c']} | {st_train['digits']} | {st_train['punct']} | {st_train['w_mean']} / {st_train['w_max']} px |
| `val` | {st_val['count']} | {st_val['pdfs']} | {st_val['len_min']} / {st_val['len_mean']} / {st_val['len_max']} | {st_val['ge40c']} | {st_val['digits']} | {st_val['punct']} | {st_val['w_mean']} / {st_val['w_max']} px |
| `test` (original held-out preserved verbatim) | {st_test['count']} | {st_test['pdfs']} | {st_test['len_min']} / {st_test['len_mean']} / {st_test['len_max']} | {st_test['ge40c']} | {st_test['digits']} | {st_test['punct']} | {st_test['w_mean']} / {st_test['w_max']} px |
| **Combined Total** | **{st_all['count']}** | **{st_all['pdfs']}** | **{st_all['len_min']} / {st_all['len_mean']} / {st_all['len_max']}** | **{st_all['ge40c']}** | **{st_all['digits']}** | **{st_all['punct']}** | **{st_all['w_mean']} / {st_all['w_max']} px** |

## 3. Leakage Verification Assertions
- Cross-split `source_pdf` overlap: `{leakage['pdf_overlap']}`
- Cross-split normalized text overlap: `{leakage['text_overlap']}`
- Cross-split perceptual `dHash <= 3` overlap: `{leakage['dhash_overlap']}`

## 4. Visual QA Sheet
- Rendered at `{qa_path}`.
"""
    report_path.write_text(md, encoding="utf-8")
    print(f"Built splits_v3 cleanly: total={st_all['count']} | train={st_train['count']} | val={st_val['count']} | test={st_test['count']} | leakage={leakage}")


if __name__ == "__main__":
    main()
