"""Configuration, cache routing, deterministic seeding, and logging utilities."""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def load_config(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load YAML configuration and resolve path strings into absolute Paths where needed."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def configure_environment(cfg: Dict[str, Any]) -> None:
    """Route Hugging Face and Torch caches to E:/project BEFORE importing transformers/diffusers."""
    paths = cfg["paths"]
    hf_cache = str(Path(paths["hf_cache_dir"]))
    torch_cache = str(Path(paths["torch_cache_dir"]))
    Path(hf_cache).mkdir(parents=True, exist_ok=True)
    Path(torch_cache).mkdir(parents=True, exist_ok=True)

    os.environ["HF_HOME"] = hf_cache
    os.environ["HUGGINGFACE_HUB_CACHE"] = hf_cache
    os.environ["TRANSFORMERS_CACHE"] = hf_cache
    os.environ["TORCH_HOME"] = torch_cache
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"


def setup_logging(cfg: Dict[str, Any], run_name: str) -> logging.Logger:
    """Configure console + file logging under logs_dir."""
    logs_dir = Path(cfg["paths"]["logs_dir"])
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = logs_dir / f"{run_name}.log"

    logger = logging.getLogger("personalscript")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


def set_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch (when imported)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
