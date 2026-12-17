"""Step 7 runner: Fair 3-way evaluation + fresh checkpoint reload verification."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import configure_environment, load_config, set_seed, setup_logging

configure_environment(load_config())

from src.evaluation.evaluate_three_models import run_three_way_evaluation
from src.models.emuru_wrapper import Emuru, prepare_emuru_image, tight_trim_line_image
from src.training.train_emuru_lora import load_adapter_bundle, select_clean_style_ref_v3


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    logger = setup_logging(cfg, "v3_three_way_eval")

    splits_dir = Path(cfg["paths"]["processed_dir"]) / "splits_v3"
    val_recs = [json.loads(l) for l in (splits_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    test_recs = [json.loads(l) for l in (splits_dir / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    exp_dir = Path(cfg["paths"]["experiments_dir"])
    v2_adapter = exp_dir / "emuru_pilot_v2" / "best_adapter"
    v3_adapter = exp_dir / "emuru_pilot_v3" / "best_adapter"
    out_dir = Path(cfg["paths"]["outputs_dir"]) / "fine_tuned" / "emuru_pilot_v3"
    comp_dir = Path(cfg["paths"]["outputs_dir"]) / "comparisons"

    report = run_three_way_evaluation(
        cfg=cfg,
        val_records=val_recs,
        test_records=test_recs,
        pilot_v2_adapter=v2_adapter,
        pilot_v3_adapter=v3_adapter,
        out_dir=out_dir,
        comp_dir=comp_dir,
        max_new_tokens=224,
    )
    logger.info("3-way eval summary: %s", json.dumps(report["summary"], indent=2))

    # Fresh checkpoint reload & generation verification
    mcfg = cfg["model"]
    base_model, info = Emuru.from_hf_checkpoint(
        emuru_repo=mcfg["emuru_repo"],
        vae_repo=mcfg["vae_repo"],
        tokenizer_repo=mcfg["tokenizer_repo"],
        t5_base_config=mcfg["t5_base_config"],
    )
    assert info["missing_keys"] == [] and info["unexpected_keys"] == []
    reloaded = load_adapter_bundle(base_model, v3_adapter, device="cuda")
    style_ref = select_clean_style_ref_v3(val_recs)
    s_t = prepare_emuru_image(tight_trim_line_image(Image.open(style_ref["image"]))).to("cuda")
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        reload_im = reloaded.generate_line(
            style_text=style_ref["text"],
            gen_text="PersonalScript AI verified reload check on unseen text.",
            style_img=s_t,
            max_new_tokens=224,
        )
    reload_path = out_dir / "reload_verification.png"
    reload_im.save(reload_path)
    print("3-WAY EVAL & RELOAD CHECK COMPLETE. Reload image:", reload_path, "width:", reload_im.width)


if __name__ == "__main__":
    main()
