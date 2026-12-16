"""Run Step 1 QA check for curved-rule removal on 6 difficult canonical pages."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import configure_environment, load_config
from src.handwriting_extraction.curved_rule_remover import make_derule_qa_sheet

configure_environment(load_config())


def main() -> None:
    cfg = load_config()
    rendered_dir = Path(cfg["paths"]["rendered_pages_dir"])
    out_path = Path(cfg["paths"]["outputs_dir"]) / "comparisons" / "curved_derule_qa.png"

    targets = [
        "22010962_Sheet_02_p001.png",
        "CamScanner_20-04-2026_14_17_p004.png",
        "CamScanner_09-01-2026_16_37_p001.png",
        "CamScanner_15-12-2025_13_00_p001.png",
        "nlpsheet1_22010962_p001.png",
        "controlsheet4_22010962_p001.png",
    ]
    found = [rendered_dir / t for t in targets if (rendered_dir / t).exists()]
    if len(found) < 4:
        found = sorted(rendered_dir.glob("*.png"))[:6]

    make_derule_qa_sheet(found, out_path)
    print(f"Saved curved de-ruling QA sheet ({len(found)} pages) to {out_path}")


if __name__ == "__main__":
    main()
