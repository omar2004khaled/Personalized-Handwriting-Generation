"""Local CLI to generate realistic personalized handwritten pages and multi-page PDFs from typed text."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import configure_environment, load_config, set_seed, setup_logging

configure_environment(load_config())

from src.document_layout.page_composer import PageLayoutConfig, compose_handwritten_pages, export_pages_to_pdf
from src.generation.line_generator import PersonalizedHandwritingGenerator


def _resolve_best_adapter(cfg: dict, explicit: str | None) -> Path | None:
    if explicit:
        return Path(explicit)
    exp_dir = Path(cfg["paths"]["experiments_dir"])
    for cand in ("emuru_v4", "emuru_pilot_v3", "emuru_pilot_v2"):
        p = exp_dir / cand / "best_adapter"
        if p.exists():
            return p
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate handwritten pages using PersonalScript AI")
    parser.add_argument("--text", type=str, default=None, help="Input text string")
    parser.add_argument("--text_file", type=str, default=None, help="Path to UTF-8 text file")
    parser.add_argument("--adapter", type=str, default=None, help="Path to LoRA best_adapter directory")
    parser.add_argument("--paper", choices=["lined_notebook", "a4_blank", "cream_paper"], default="lined_notebook")
    parser.add_argument("--max_chars", type=int, default=52, help="Max characters per wrapped line")
    parser.add_argument("--out_dir", type=str, default="E:/project/outputs/documents")
    parser.add_argument("--name", type=str, default="handwritten_output")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.text and not args.text_file:
        raise ValueError("Provide either --text or --text_file.")
    input_text = Path(args.text_file).read_text(encoding="utf-8") if args.text_file else args.text

    cfg = load_config()
    set_seed(args.seed)
    logger = setup_logging(cfg, "generate_page")

    adapter_dir = _resolve_best_adapter(cfg, args.adapter)
    logger.info("Using adapter: %s | paper=%s", adapter_dir, args.paper)

    gen = PersonalizedHandwritingGenerator(cfg=cfg, adapter_dir=adapter_dir, seed=args.seed, merge_lora=True)
    line_items = gen.generate_document_lines(input_text, max_chars_per_line=args.max_chars)
    layout_cfg = PageLayoutConfig(paper_style=args.paper, seed=args.seed)
    pages = compose_handwritten_pages(line_items, cfg=layout_cfg)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_paths = []
    for i, page in enumerate(pages, start=1):
        pp = out_dir / (f"{args.name}.png" if len(pages) == 1 else f"{args.name}_page_{i:03d}.png")
        page.save(pp)
        png_paths.append(str(pp))

    pdf_path = out_dir / f"{args.name}.pdf"
    export_pages_to_pdf(pages, pdf_path)

    meta = {
        "adapter": str(adapter_dir),
        "paper_style": args.paper,
        "num_lines": len(line_items),
        "num_pages": len(pages),
        "collapsed_lines": sum(1 for l in line_items if l["stats"].get("is_collapsed")),
        "png_paths": png_paths,
        "pdf_path": str(pdf_path),
    }
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
