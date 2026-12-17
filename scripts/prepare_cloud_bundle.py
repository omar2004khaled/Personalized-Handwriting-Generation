"""Package private V4 dataset, source code, and baseline adapters into a portable cloud bundle (0 PDFs, 0 credentials)."""

from __future__ import annotations

import json
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import load_config


def build_cloud_bundle() -> Dict[str, Any]:
    cfg = load_config()
    root = Path(cfg["paths"]["project_root"])
    sp_dir = Path(cfg["paths"]["processed_dir"]) / ("splits_v4" if (Path(cfg["paths"]["processed_dir"]) / "splits_v4" / "train.jsonl").exists() else "splits_v3")

    bundle_root = Path(cfg["paths"]["processed_dir"]).parent / "cloud_bundle" / "personalscript_v4_private"
    if bundle_root.exists():
        shutil.rmtree(bundle_root)
    bundle_root.mkdir(parents=True, exist_ok=True)

    # 1. Copy clean src/, configs/, and baseline Pilot v2/v3 adapters
    shutil.copytree(root / "src", bundle_root / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (bundle_root / "configs").mkdir(exist_ok=True)

    exp_src = Path(cfg["paths"]["experiments_dir"])
    for exp_name in ("emuru_pilot_v2", "emuru_pilot_v3"):
        src_ad = exp_src / exp_name / "best_adapter"
        if src_ad.exists():
            shutil.copytree(src_ad, bundle_root / "models" / "experiments" / exp_name / "best_adapter")

    # 2. Copy split images & rewrite portable relative paths inside bundle/data/
    data_out = bundle_root / "data"
    v4_imgs_dir = data_out / "v4_clean" / "lines_h64"
    test_imgs_dir = data_out / "test_imgs"
    sp_out = data_out / "splits_v4"
    v4_imgs_dir.mkdir(parents=True, exist_ok=True)
    test_imgs_dir.mkdir(parents=True, exist_ok=True)
    sp_out.mkdir(parents=True, exist_ok=True)

    copied_imgs = 0
    for split_name in ("train", "val", "test"):
        in_p = sp_dir / f"{split_name}.jsonl"
        rows = [json.loads(l) for l in in_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        portable_rows: List[Dict[str, Any]] = []
        dst_folder = test_imgs_dir if split_name == "test" else v4_imgs_dir
        rel_prefix = "data/test_imgs" if split_name == "test" else "data/v4_clean/lines_h64"

        for r in rows:
            src_img = Path(r["image"])
            if not src_img.exists():
                continue
            dst_img = dst_folder / f"{r['id']}.png"
            shutil.copy2(src_img, dst_img)
            copied_imgs += 1
            pr = dict(r)
            pr["image"] = f"{rel_prefix}/{r['id']}.png"
            pr.pop("orig_image", None)
            pr.pop("raw_image", None)
            pr.pop("page_image", None)
            pr.pop("source_image", None)
            portable_rows.append(pr)

        (sp_out / f"{split_name}.jsonl").write_text(
            "\n".join(json.dumps(x) for x in portable_rows) + "\n", encoding="utf-8"
        )

    # 3. Portable relative config for cloud execution
    cloud_cfg = {
        "seed": cfg["seed"],
        "paths": {
            "project_root": ".",
            "raw_pdfs_dir": "./data",
            "rendered_pages_dir": "./data",
            "extracted_lines_dir": "./data",
            "transcriptions_dir": "./data",
            "manifests_dir": "./data/manifests",
            "processed_dir": "./data",
            "hf_cache_dir": "./models/hf_cache",
            "torch_cache_dir": "./models/torch_cache",
            "pretrained_dir": "./models/pretrained",
            "experiments_dir": "./models/experiments",
            "outputs_dir": "./outputs",
            "logs_dir": "./logs",
        },
        "dataset": cfg["dataset"],
        "ocr": cfg["ocr"],
        "model": cfg["model"],
        "training_smoke_test": cfg["training_smoke_test"],
    }
    (bundle_root / "configs" / "default.yaml").write_text(yaml.safe_dump(cloud_cfg, sort_keys=False), encoding="utf-8")

    # 4. Private Kaggle dataset metadata (requires local user dataset slug placeholder when uploaded)
    kaggle_ds_meta = {
        "title": "PersonalScript AI Private V4 Dataset and Code",
        "id": "REPLACE_WITH_KAGGLE_USERNAME/personalscript-v4-private",
        "isPrivate": True,
        "licenses": [{"name": "other"}],
    }
    (bundle_root / "dataset-metadata.json").write_text(json.dumps(kaggle_ds_meta, indent=2), encoding="utf-8")

    # 5. Zip archive for single-file upload to Google Colab or Kaggle
    zip_path = bundle_root.parent / "personalscript_v4_private.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(bundle_root.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(bundle_root).as_posix())

    # Guardrail verification: zero PDFs or credentials
    bad_files = [str(p) for p in bundle_root.rglob("*") if p.suffix.lower() == ".pdf" or "kaggle.json" in p.name.lower()]
    assert not bad_files, f"Unsafe files detected in cloud bundle: {bad_files}"

    info = {
        "bundle_dir": str(bundle_root),
        "zip_path": str(zip_path),
        "zip_size_mb": round(zip_path.stat().st_size / (1024 ** 2), 2),
        "copied_images": copied_imgs,
        "splits_used": str(sp_dir),
    }
    print(json.dumps(info, indent=2))
    return info


if __name__ == "__main__":
    build_cloud_bundle()
