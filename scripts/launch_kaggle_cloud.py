"""Automate private Kaggle GPU dataset upload, training kernel launch, and output retrieval when kaggle.json exists."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import load_config


def main() -> int:
    cfg = load_config()
    root = Path(cfg["paths"]["project_root"])
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"

    if not kaggle_json.exists():
        print("KAGGLE_AUTH_MISSING: C:\\Users\\OMAR\\.kaggle\\kaggle.json not found.")
        print("One-time user step for Cloud GPU execution:")
        print("  Option A (Kaggle CLI Automated): Go to https://www.kaggle.com/settings -> API -> Create New Token -> save kaggle.json to C:\\Users\\OMAR\\.kaggle\\kaggle.json, then run:")
        print("     E:\\project\\.venv\\Scripts\\python.exe E:\\project\\scripts\\launch_kaggle_cloud.py")
        print("  Option B (Google Colab / Kaggle Web UI): Upload E:\\project\\notebooks\\PersonalScript_V4_Cloud_GPU_Train.ipynb AND E:\\project\\data\\cloud_bundle\\personalscript_v4_private.zip into a private Colab T4 GPU runtime or private Kaggle Notebook (GPU enabled) and Run All.")
        return 2

    creds = json.loads(kaggle_json.read_text(encoding="utf-8"))
    username = creds["username"]

    bundle_dir = root / "data" / "cloud_bundle" / "personalscript_v4_private"
    meta_p = bundle_dir / "dataset-metadata.json"
    ds_meta = json.loads(meta_p.read_text(encoding="utf-8"))
    ds_slug = f"{username}/personalscript-v4-private"
    ds_meta["id"] = ds_slug
    ds_meta["isPrivate"] = True
    meta_p.write_text(json.dumps(ds_meta, indent=2), encoding="utf-8")

    # Upload or version private dataset
    subprocess.run(["kaggle", "datasets", "create", "-p", str(bundle_dir), "--dir-mode", "zip"], check=False)

    # Create private GPU kernel directory
    k_dir = root / "data" / "cloud_bundle" / "kaggle_kernel"
    k_dir.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copy2(root / "notebooks" / "PersonalScript_V4_Cloud_GPU_Train.ipynb", k_dir / "PersonalScript_V4_Cloud_GPU_Train.ipynb")
    kernel_meta = {
        "id": f"{username}/personalscript-v4-cloud-gpu",
        "title": "PersonalScript V4 Cloud GPU",
        "code_file": "PersonalScript_V4_Cloud_GPU_Train.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [ds_slug],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (k_dir / "kernel-metadata.json").write_text(json.dumps(kernel_meta, indent=2), encoding="utf-8")

    subprocess.run(["kaggle", "kernels", "push", "-p", str(k_dir)], check=True)
    print(f"Launched PRIVATE Kaggle GPU kernel: {kernel_meta['id']}")

    # Poll until complete
    while True:
        res = subprocess.run(["kaggle", "kernels", "status", kernel_meta["id"]], capture_output=True, text=True, check=True)
        out = res.stdout.strip()
        print(out)
        if "complete" in out.lower():
            break
        if "error" in out.lower() or "cancel" in out.lower():
            raise RuntimeError(f"Kaggle kernel failed: {out}")
        time.sleep(30)

    dl_dir = root / "outputs" / "cloud_downloads"
    dl_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["kaggle", "kernels", "output", kernel_meta["id"], "-p", str(dl_dir)], check=True)
    print("Downloaded cloud deliverables into:", dl_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
