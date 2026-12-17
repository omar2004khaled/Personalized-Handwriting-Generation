"""Local resumable HTML verification interface for PersonalScript AI transcriptions."""

from __future__ import annotations

import json
import logging
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import parse_qs, urlparse

logger = logging.getLogger("personalscript.review_app")

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>PersonalScript AI — Handwriting Verification</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }
  .wrap { max-width: 1100px; margin: 0 auto; }
  .header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; }
  .stats { display: flex; gap: 12px; flex-wrap: wrap; font-size: 14px; }
  .pill { background: #1e293b; border: 1px solid #334155; padding: 6px 12px; border-radius: 999px; }
  .card { background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 20px; }
  .img-box { background: #ffffff; padding: 14px; border-radius: 8px; overflow-x: auto; text-align: center; margin: 14px 0; }
  .img-box img { max-height: 160px; image-rendering: auto; }
  .meta { font-size: 13px; color: #94a3b8; display: flex; gap: 16px; flex-wrap: wrap; }
  .badge { padding: 2px 8px; border-radius: 4px; font-weight: 600; font-size: 12px; }
  .b-ok { background: #065f46; color: #a7f3d0; }
  .b-warn { background: #78350f; color: #fde68a; }
  .b-eq { background: #7f1d1d; color: #fecaca; }
  textarea { width: 100%; box-sizing: border-box; font-size: 18px; padding: 10px; border-radius: 8px; border: 1px solid #475569; background: #0f172a; color: #f8fafc; font-family: monospace; margin-top: 8px; }
  .controls { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 14px; align-items: center; }
  button { padding: 10px 18px; border-radius: 8px; border: none; font-weight: 600; cursor: pointer; font-size: 14px; }
  .btn-accept { background: #10b981; color: #052e16; }
  .btn-reject { background: #ef4444; color: #fff; }
  .btn-skip { background: #475569; color: #f8fafc; }
  select { padding: 9px 12px; border-radius: 8px; background: #0f172a; color: #f8fafc; border: 1px solid #475569; }
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <h2>PersonalScript AI — Handwriting Verification</h2>
    <div class="stats" id="stats">Loading stats...</div>
  </div>
  <div class="controls" style="margin-bottom: 12px;">
    <label>Filter bucket:
      <select id="bucketFilter" onchange="loadItem(0)">
        <option value="all_unreviewed">All Unreviewed</option>
        <option value="A_high_confidence">Cat A: High-Confidence</option>
        <option value="B_needs_human_verification">Cat B: Needs Verification</option>
        <option value="prose_priority">Prose Priority</option>
        <option value="prose_needs_review">Prose Needs Review</option>
        <option value="equation_or_math">Equations / Math</option>
        <option value="reviewed">Already Reviewed</option>
      </select>
    </label>
    <button class="btn-skip" onclick="step(-1)">&larr; Prev</button>
    <button class="btn-skip" onclick="step(1)">Next &rarr;</button>
  </div>
  <div class="card" id="card">Loading...</div>
</div>
<script>
let currentList = [];
let currentIdx = 0;

async function refreshStats() {
  const r = await fetch('/api/stats');
  const s = await r.json();
  document.getElementById('stats').innerHTML =
    `<span class="pill">Candidates: ${s.total_candidates}</span>` +
    `<span class="pill" style="color:#6ee7b7">Verified: ${s.verified}</span>` +
    `<span class="pill" style="color:#fca5a5">Rejected: ${s.rejected}</span>` +
    `<span class="pill">Remaining: ${s.remaining}</span>`;
}

async function loadItem(idx) {
  const bucket = document.getElementById('bucketFilter').value;
  const r = await fetch(`/api/queue?bucket=${encodeURIComponent(bucket)}`);
  const d = await r.json();
  currentList = d.items || [];
  currentIdx = Math.max(0, Math.min(idx, Math.max(0, currentList.length - 1)));
  renderCurrent();
  refreshStats();
}

function step(delta) {
  if (!currentList.length) return;
  currentIdx = Math.max(0, Math.min(currentList.length - 1, currentIdx + delta));
  renderCurrent();
}

function renderCurrent() {
  const card = document.getElementById('card');
  if (!currentList.length) {
    card.innerHTML = '<h3>No items in this bucket!</h3>';
    return;
  }
  const item = currentList[currentIdx];
  const imgUrl = `/api/image?path=${encodeURIComponent(item.image)}`;
  const origSrc = item.orig_image || item.raw_image || item.image;
  const origUrl = `/api/image?path=${encodeURIComponent(origSrc)}`;
  const rawUrl = item.raw_image ? `/api/image?path=${encodeURIComponent(item.raw_image)}` : imgUrl;
  const eqBadge = item.is_equation ? '<span class="badge b-eq">EQUATION FLAG</span>' : '<span class="badge b-ok">PROSE</span>';
  const revReason = item.review_reason ? `<span class="badge b-warn">Review: ${escapeHtml(item.review_reason)}</span>` : '';
  const dupBadge = item.duplicate_warning ? '<span class="badge b-eq">DUPLICATE WARNING</span>' : '';
  const conf = (item.ocr_confidence || 0).toFixed(3);
  const agree = item.dual_ocr_agreement != null ? item.dual_ocr_agreement.toFixed(3) : 'N/A';
  card.innerHTML = `
    <div class="meta">
      <span><strong>#${currentIdx + 1}/${currentList.length}</strong> (${item.id})</span>
      <span>Source: <strong>${item.source_pdf}</strong> p.${item.page}</span>
      <span>Width(h64): ${item.width_h64}px</span>
      <span>TrOCR-Large conf: <strong>${conf}</strong> | Dual agree: <strong>${agree}</strong></span>
      ${eqBadge}
      ${revReason}
      ${dupBadge}
    </div>
    <div class="img-box">
      <div style="font-size:11px;color:#475569;text-align:left;margin-bottom:4px;">Processed V4 / h64:</div>
      <img id="previewImg" src="${imgUrl}" alt="processed handwriting line" />
      <div style="font-size:11px;color:#475569;text-align:left;margin:8px 0 4px;">Original / Source Crop:</div>
      <img id="origImg" src="${origUrl}" alt="original handwriting line" />
    </div>
    <div>
      <button class="btn-skip" onclick="toggleRaw('${imgUrl}', '${rawUrl}')">Toggle h64 / Raw Crop</button>
      <span style="font-size:12px;color:#94a3b8;margin-left:10px;">TrOCR-Base: ${escapeHtml(item.text_ocr_base || '')}</span>
    </div>
    <label style="display:block;margin-top:12px;">Exact Handwritten Transcription (edit if needed):</label>
    <textarea id="txtBox" rows="2">${escapeHtml(item.verified_text || item.text_ocr || '')}</textarea>
    <div class="controls">
      <button class="btn-accept" onclick="submitDecision('verified')">Accept &amp; Save (Ctrl+Enter)</button>
      <select id="rejectReason">
        <option value="equation">Reject: Equation / Math</option>
        <option value="bad_segmentation">Reject: Bad Segmentation / Multi-line</option>
        <option value="diagram">Reject: Diagram / Table</option>
        <option value="unreadable">Reject: Unreadable / Cut-off</option>
        <option value="non_english">Reject: Non-English / Header</option>
        <option value="duplicate">Reject: Duplicate</option>
        <option value="uncertain">Reject: Uncertain</option>
      </select>
      <button class="btn-reject" onclick="submitDecision('rejected')">Reject</button>
      <button class="btn-skip" onclick="step(1)">Skip</button>
    </div>
  `;
}

let showingRaw = false;
function toggleRaw(h64u, rawu) {
  showingRaw = !showingRaw;
  document.getElementById('previewImg').src = showingRaw ? rawu : h64u;
}

function escapeHtml(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

async function submitDecision(status) {
  const item = currentList[currentIdx];
  const text = document.getElementById('txtBox').value.trim();
  const reason = status === 'rejected' ? document.getElementById('rejectReason').value : '';
  if (status === 'verified' && !text) { alert('Transcription cannot be empty when accepting.'); return; }
  await fetch('/api/decision', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ id: item.id, status, text, reject_reason: reason })
  });
  await loadItem(currentIdx);
}

document.addEventListener('keydown', (e) => {
  if (e.ctrlKey && e.key === 'Enter') { e.preventDefault(); submitDecision('verified'); }
});

loadItem(0);
</script>
</body>
</html>
"""


class VerificationStore:
    """Thread-safe persistent JSONL store for resumable human transcription verification."""

    def __init__(self, candidates_path: Path, verified_path: Path, allowed_data_root: Path) -> None:
        self.candidates_path = Path(candidates_path)
        self.verified_path = Path(verified_path)
        self.allowed_data_root = Path(allowed_data_root).resolve()
        self._lock = threading.Lock()

        self.candidates: List[Dict[str, Any]] = []
        if self.candidates_path.exists():
            self.candidates = [
                json.loads(l) for l in self.candidates_path.read_text(encoding="utf-8").splitlines() if l.strip()
            ]
        self.by_id: Dict[str, Dict[str, Any]] = {r["id"]: r for r in self.candidates}
        self.decisions: Dict[str, Dict[str, Any]] = {}
        self._load_existing_decisions()

    def _load_existing_decisions(self) -> None:
        if not self.verified_path.exists():
            return
        for line in self.verified_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            self.decisions[rec["id"]] = rec

    def _flush_decisions(self) -> None:
        self.verified_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.verified_path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for rec in self.decisions.values():
                f.write(json.dumps(rec) + "\n")
        os.replace(tmp, self.verified_path)

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            verified = sum(1 for d in self.decisions.values() if d.get("status") == "verified")
            rejected = sum(1 for d in self.decisions.values() if d.get("status") == "rejected")
            rej_breakdown: Dict[str, int] = {}
            for d in self.decisions.values():
                if d.get("status") == "rejected":
                    rsn = d.get("reject_reason", "unspecified")
                    rej_breakdown[rsn] = rej_breakdown.get(rsn, 0) + 1
            return {
                "total_candidates": len(self.candidates),
                "verified": verified,
                "rejected": rejected,
                "remaining": max(0, len(self.candidates) - verified - rejected),
                "rejection_breakdown": rej_breakdown,
            }

    def get_queue(self, bucket: str = "all_unreviewed", limit: int = 200) -> List[Dict[str, Any]]:
        with self._lock:
            items: List[Dict[str, Any]] = []
            for r in self.candidates:
                dec = self.decisions.get(r["id"])
                if bucket == "reviewed":
                    if dec is not None:
                        merged = dict(r)
                        merged["verified_text"] = dec.get("text", "")
                        merged["decision_status"] = dec.get("status")
                        items.append(merged)
                else:
                    if dec is not None:
                        continue
                    if bucket == "all_unreviewed" or r.get("ocr_bucket") == bucket or r.get("category_v4") == bucket:
                        items.append(r)
                if len(items) >= limit:
                    break
            return items

    def record_decision(
        self,
        item_id: str,
        status: str,
        text: str = "",
        reject_reason: str = "",
        verified_by: str = "human_ui",
    ) -> Dict[str, Any]:
        if status not in ("verified", "rejected"):
            raise ValueError(f"Invalid decision status: {status}")
        with self._lock:
            base = self.by_id.get(item_id, {"id": item_id})
            rec = {
                "id": item_id,
                "image": base.get("image", ""),
                "raw_image": base.get("raw_image", ""),
                "text": text.strip(),
                "text_ocr": base.get("text_ocr", ""),
                "ocr_confidence": base.get("ocr_confidence", 0.0),
                "dual_ocr_agreement": base.get("dual_ocr_agreement"),
                "source_pdf": base.get("source_pdf", ""),
                "page": base.get("page", 0),
                "line_idx": base.get("line_idx", 0),
                "part_idx": base.get("part_idx", 1),
                "width_h64": base.get("width_h64", 0),
                "writer_id": base.get("writer_id", "writer_001"),
                "status": status,
                "verified": status == "verified",
                "reject_reason": reject_reason if status == "rejected" else "",
                "verified_by": verified_by,
            }
            self.decisions[item_id] = rec
            self._flush_decisions()
            return rec


def create_review_server(store: VerificationStore, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Create a local HTTP server bound to the given VerificationStore."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _send_json(self, obj: Any, code: int = 200) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/stats":
                self._send_json(store.get_stats())
                return
            if parsed.path == "/api/queue":
                qs = parse_qs(parsed.query)
                bucket = qs.get("bucket", ["all_unreviewed"])[0]
                self._send_json({"items": store.get_queue(bucket=bucket)})
                return
            if parsed.path == "/api/image":
                qs = parse_qs(parsed.query)
                img_path_str = qs.get("path", [""])[0]
                try:
                    p = Path(img_path_str).resolve()
                    p.relative_to(store.allowed_data_root)
                except Exception:
                    self.send_error(403, "Forbidden path")
                    return
                if not p.is_file():
                    self.send_error(404, "Image not found")
                    return
                data = p.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_error(404, "Not found")

        def do_POST(self) -> None:
            if self.path != "/api/decision":
                self.send_error(404, "Not found")
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            rec = store.record_decision(
                item_id=payload["id"],
                status=payload["status"],
                text=payload.get("text", ""),
                reject_reason=payload.get("reject_reason", ""),
            )
            self._send_json({"ok": True, "record": rec})

    return ThreadingHTTPServer((host, port), Handler)
