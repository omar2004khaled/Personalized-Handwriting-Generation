"""Document-grouped train/val/test dataset splitting with duplicate removal."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image

from src.pdf_processing.inventory import compute_dhash, hamming_distance


def normalize_text_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def deduplicate_verified_records(records: List[Dict[str, Any]], dhash_thresh: int = 3) -> Tuple[List[Dict[str, Any]], int]:
    """Remove exact text duplicates and perceptual image duplicates from verified samples."""
    seen_texts = set()
    seen_hashes: List[int] = []
    kept: List[Dict[str, Any]] = []
    removed = 0
    for r in records:
        tkey = normalize_text_key(r["text"])
        if tkey in seen_texts:
            removed += 1
            continue
        img_p = Path(r["image"])
        dh = compute_dhash(Image.open(img_p)) if img_p.exists() else None
        if dh is not None and any(hamming_distance(dh, h) <= dhash_thresh for h in seen_hashes):
            removed += 1
            continue
        seen_texts.add(tkey)
        if dh is not None:
            seen_hashes.append(dh)
        kept.append(r)
    return kept, removed


def split_by_source_pdf(
    records: List[Dict[str, Any]],
    seed: int = 42,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
) -> Dict[str, List[Dict[str, Any]]]:
    """Split verified samples strictly grouped by source_pdf so no page/doc leaks across splits."""
    by_pdf: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        by_pdf.setdefault(r["source_pdf"], []).append(r)

    pdfs = sorted(by_pdf.keys())
    rng = random.Random(seed)
    rng.shuffle(pdfs)
    # Sort largest-first after deterministic tie-breaking shuffle to balance group counts greedily
    pdfs.sort(key=lambda k: len(by_pdf[k]), reverse=True)

    total = len(records)
    target_test = max(1, int(round(total * test_ratio)))
    target_val = max(1, int(round(total * val_ratio)))

    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    # Assign smallest/medium PDFs greedily to test and val to hit ~10% each while keeping >=1 PDF each
    rev_pdfs = list(reversed(pdfs))
    assigned = set()
    for p in rev_pdfs:
        if len(splits["test"]) < target_test and len(by_pdf[p]) <= max(target_test + 10, int(0.18 * total)):
            splits["test"].extend(by_pdf[p])
            assigned.add(p)
        elif len(splits["val"]) < target_val and len(by_pdf[p]) <= max(target_val + 10, int(0.18 * total)):
            splits["val"].extend(by_pdf[p])
            assigned.add(p)

    for p in pdfs:
        if p not in assigned:
            splits["train"].extend(by_pdf[p])

    # Fallback if dataset has very few PDFs
    if not splits["test"] and len(pdfs) >= 3:
        p = rev_pdfs[0]
        splits["train"] = [r for r in splits["train"] if r["source_pdf"] != p]
        splits["test"].extend(by_pdf[p])
    if not splits["val"] and len(pdfs) >= 3:
        p = next((x for x in rev_pdfs if all(r["source_pdf"] != x for r in splits["test"])), rev_pdfs[1])
        splits["train"] = [r for r in splits["train"] if r["source_pdf"] != p]
        splits["val"].extend(by_pdf[p])

    return splits
