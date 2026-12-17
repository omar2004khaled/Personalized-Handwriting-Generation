"""Launch the local resumable HTML transcription verification server."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import load_config
from src.transcription.review_app import VerificationStore, create_review_server


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch local PersonalScript AI HTML review tool")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--candidates", type=str, default=None, help="Optional path to OCR candidates JSONL")
    parser.add_argument("--verified", type=str, default=None, help="Optional path to verified output JSONL")
    args = parser.parse_args()

    cfg = load_config()
    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    data_root = Path(cfg["paths"]["project_root"]) / "data"
    cand_path = Path(args.candidates) if args.candidates else (manifests_dir / "v2_ocr_candidates.jsonl")
    ver_path = Path(args.verified) if args.verified else (manifests_dir / "verified_dataset.jsonl")
    store = VerificationStore(
        candidates_path=cand_path,
        verified_path=ver_path,
        allowed_data_root=data_root,
    )
    server = create_review_server(store, host=args.host, port=args.port)
    print(f"Verification UI running at http://{args.host}:{args.port} | Stats: {store.get_stats()}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Shutting down verification UI.")
        server.server_close()


if __name__ == "__main__":
    main()
