"""Step 1: Inspect, orient upright, QA, and deduplicate the 180 new handwriting images."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import configure_environment, load_config

configure_environment(load_config())

from src.handwriting_extraction.orientation import detect_and_fix_page_orientation
from src.pdf_processing.inventory import compute_dhash, hamming_distance
from src.transcription.chunked_ocr import ChunkedLocalTrOCR


def render_rotated_qa(rot_items: List[Dict[str, Any]], out_path: Path) -> None:
    """Render thumbnails of all rotated pages after orientation correction for visual verification."""
    if not rot_items:
        return
    cols = 4
    rows = (len(rot_items) + cols - 1) // cols
    tw, th = 320, 440
    pad = 16
    canvas = Image.new("RGB", (cols * (tw + pad) + pad, rows * (th + 36) + 44), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((14, 10), f"Oriented Landscape/Flipped Pages QA (N={len(rot_items)}) - Verify All Upright", fill="black", font=font)

    for idx, item in enumerate(rot_items):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (tw + pad)
        y0 = 38 + r * (th + 36)
        im = Image.open(item["oriented_path"]).convert("RGB")
        im.thumbnail((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(im, (x0, y0 + 18))
        draw.text((x0, y0), f"{item['filename']} | rot={item['applied_ccw_deg']}deg", fill="navy", font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    cfg = load_config()
    new_dir = Path(cfg["paths"]["raw_pdfs_dir"]) / "new"
    out_pages_dir = Path(cfg["paths"]["processed_dir"]) / "v3_new180" / "oriented_pages"
    out_pages_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir = Path(cfg["paths"]["manifests_dir"])

    files = sorted([p for p in new_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")],
                   key=lambda p: int(p.stem.split("_")[-1]) if p.stem.split("_")[-1].isdigit() else p.name)
    print(f"Discovered {len(files)} images in {new_dir}")

    # Load existing 380 canonical page dHashes (read-only)
    existing_pages_dir = Path(cfg["paths"]["rendered_pages_dir"])
    existing_hashes: Dict[str, int] = {}
    for p in sorted(existing_pages_dir.glob("*.png")):
        existing_hashes[p.name] = compute_dhash(Image.open(p))

    # Initialize local TrOCR-base for orientation scoring
    scorer = ChunkedLocalTrOCR("microsoft/trocr-base-handwritten", device="cuda")

    inventory: List[Dict[str, Any]] = []
    internal_hashes: Dict[str, int] = {}
    rotated_items: List[Dict[str, Any]] = []
    dup_thresh = int(cfg["dataset"].get("dhash_near_dup_threshold", 4))

    for p in files:
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        im = Image.open(p)
        orig_w, orig_h = im.size
        orig_mode = im.mode
        orig_fmt = im.format

        upright_im, ccw_deg, orient_info = detect_and_fix_page_orientation(im, ocr_scorer=scorer)
        page_num = int(p.stem.split("_")[-1]) if p.stem.split("_")[-1].isdigit() else 0
        block_idx = ((page_num - 1) // 10) + 1 if page_num > 0 else 1
        out_name = f"new_{page_num:03d}.png" if page_num > 0 else f"{p.stem}.png"
        out_path = out_pages_dir / out_name
        upright_im.convert("RGB").save(out_path)

        dh = compute_dhash(upright_im)

        # Check cross-dup against existing 380 pages
        best_ex_name, best_ex_dist = None, 999
        for ename, eh in existing_hashes.items():
            d = hamming_distance(dh, eh)
            if d < best_ex_dist:
                best_ex_dist = d
                best_ex_name = ename

        # Check internal near-dup against earlier new pages
        best_int_name, best_int_dist = None, 999
        for iname, ih in internal_hashes.items():
            d = hamming_distance(dh, ih)
            if d < best_int_dist:
                best_int_dist = d
                best_int_name = iname

        is_cross_dup = best_ex_dist <= dup_thresh
        is_internal_dup = best_int_dist <= dup_thresh
        is_dup = is_cross_dup or is_internal_dup
        if not is_internal_dup:
            internal_hashes[out_name] = dh

        rec = {
            "filename": p.name,
            "source_image": str(p),
            "oriented_path": str(out_path),
            "source_pdf": f"new_batch_b{block_idx:02d}",
            "page": page_num,
            "format": orig_fmt,
            "mode": orig_mode,
            "sha256": sha,
            "orig_width": orig_w,
            "orig_height": orig_h,
            "oriented_width": upright_im.width,
            "oriented_height": upright_im.height,
            "applied_ccw_deg": ccw_deg,
            "dhash": str(dh),
            "best_existing_match": best_ex_name,
            "best_existing_dhash_dist": int(best_ex_dist),
            "best_internal_match": best_int_name,
            "best_internal_dhash_dist": int(best_int_dist),
            "is_cross_duplicate": bool(is_cross_dup),
            "is_internal_duplicate": bool(is_internal_dup),
            "is_duplicate": bool(is_dup),
            "orient_info": orient_info,
        }
        inventory.append(rec)
        if ccw_deg != 0:
            rotated_items.append(rec)

    scorer.unload()

    qa_path = Path(cfg["paths"]["outputs_dir"]) / "comparisons" / "v3_new180_orientation_qa.png"
    render_rotated_qa(rotated_items, qa_path)

    inv_summary = {
        "total_images_discovered": len(inventory),
        "new_pdf_companion_path": str(Path(cfg["paths"]["raw_pdfs_dir"]) / "new.pdf"),
        "new_zip_companion_path": str(Path(cfg["paths"]["raw_pdfs_dir"]) / "new.zip"),
        "rotated_count": len(rotated_items),
        "rotated_breakdown": {
            "90_ccw": sum(1 for r in rotated_items if r["applied_ccw_deg"] == 90),
            "270_ccw_90cw": sum(1 for r in rotated_items if r["applied_ccw_deg"] == 270),
            "180_flip": sum(1 for r in rotated_items if r["applied_ccw_deg"] == 180),
        },
        "cross_duplicates_removed": sum(1 for r in inventory if r["is_cross_duplicate"]),
        "internal_duplicates_removed": sum(1 for r in inventory if r["is_internal_duplicate"]),
        "canonical_unique_new_pages": sum(1 for r in inventory if not r["is_duplicate"]),
        "borderline_existing_dhash_5_6": [
            {"file": r["filename"], "match": r["best_existing_match"], "dist": r["best_existing_dhash_dist"]}
            for r in inventory
            if 4 < r["best_existing_dhash_dist"] <= 6
        ],
        "orientation_qa_image": str(qa_path),
        "items": inventory,
    }
    inv_path = manifests_dir / "v3_new180_inventory.json"
    inv_path.write_text(json.dumps(inv_summary, indent=2), encoding="utf-8")
    print(
        f"Inventory complete: total={inv_summary['total_images_discovered']} | "
        f"rotated={inv_summary['rotated_count']} {inv_summary['rotated_breakdown']} | "
        f"cross_dups={inv_summary['cross_duplicates_removed']} | "
        f"internal_dups={inv_summary['internal_duplicates_removed']} | "
        f"unique={inv_summary['canonical_unique_new_pages']}"
    )


if __name__ == "__main__":
    main()
