"""Apply visually audited accept/reject decisions onto VerificationStore (verified_dataset.jsonl)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import load_config
from src.transcription.review_app import VerificationStore


def main() -> None:
    batch_file = Path(sys.argv[1])
    decisions: List[Dict[str, Any]] = json.loads(batch_file.read_text(encoding="utf-8"))

    cfg = load_config()
    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    data_root = Path(cfg["paths"]["project_root"]) / "data"

    idx_rows = [
        json.loads(l) for l in (manifests_dir / "verify_sheets_index.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    by_idx = {r["idx"]: r for r in idx_rows}

    store = VerificationStore(
        candidates_path=manifests_dir / "v2_ocr_candidates.jsonl",
        verified_path=manifests_dir / "verified_dataset.jsonl",
        allowed_data_root=data_root,
    )

    for d in decisions:
        row = by_idx[d["idx"]]
        store.record_decision(
            item_id=row["id"],
            status=d["status"],
            text=d.get("text", ""),
            reject_reason=d.get("reject_reason", ""),
            verified_by="visual_inspection",
        )

    print("Updated stats:", store.get_stats())


if __name__ == "__main__":
    main()
