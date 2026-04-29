#!/usr/bin/env python3
"""Append current chain king info to ~/teutonic/king_history.jsonl.

One line per call, JSONL format. Run on cron every 30-60 min to build a
24-hour dataset for judging ecosystem convergence: how often king changes,
loss trajectory across kings, whether the leader is dominant or contested.

Fields per line:
    ts            ISO-8601 poll time (UTC)
    ok            True on success, False on fetch/parse error
    hf_repo       king's HF repo (e.g. "JohnGJE/Teutonic-III-300")
    hf_revision   king's HF commit SHA
    king_hash     SHA256 over king's safetensors (same as chain payload prefix)
    reign_number  monotonic count of distinct kings since subnet start
    crowned_at    ISO-8601 when this king took the throne
    crowned_block Bittensor block height at crowning
    king_loss_from_history  king's own avg_loss from the eval that crowned it
                            (pulled from history[] if we can find it)
    challenger_repo  current eval-in-progress challenger (null if idle)
    challenger_progress     progress/total of current eval
    challenger_mu_hat       current mu_hat of in-progress eval
    error         present + non-empty on failures (gaps in data are visible)

Gaps in the log (missing rows) = cron didn't fire. Rows with ok=False + error
= fetch/parse failed but we at least recorded the attempt.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DASHBOARD_URL = os.environ.get(
    "TEUTONIC_DASHBOARD_URL",
    "https://s3.hippius.com/teutonic-sn3/dashboard.json",
)
LOG_PATH = Path(os.environ.get(
    "TEUTONIC_KING_LOG",
    str(Path.home() / "teutonic" / "king_history.jsonl"),
))


def fetch_dashboard() -> dict:
    with urllib.request.urlopen(DASHBOARD_URL, timeout=15) as r:
        return json.loads(r.read())


def _king_loss_from_history(dashboard: dict, reign_number: int) -> float | None:
    """Find the loss the current king was crowned with by scanning history."""
    hist = dashboard.get("history") or []
    # Walk backwards through history for the most recent accepted entry with
    # the matching challenger_repo as current king.
    king = dashboard.get("king") or {}
    repo = king.get("hf_repo")
    if not repo:
        return None
    for entry in hist:
        if entry.get("accepted") and entry.get("challenger_repo") == repo:
            return entry.get("avg_challenger_loss")
    return None


def build_record(dashboard: dict) -> dict:
    king = dashboard.get("king") or {}
    current = dashboard.get("current_eval") or {}
    rec: dict = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "ok": True,
        "hf_repo": king.get("hf_repo"),
        "hf_revision": king.get("king_revision"),
        "king_hash": king.get("king_hash"),
        "reign_number": king.get("reign_number"),
        "crowned_at": king.get("crowned_at"),
        "crowned_block": king.get("crowned_block"),
        "king_loss_from_history": _king_loss_from_history(
            dashboard, king.get("reign_number"),
        ),
        "challenger_repo": current.get("challenger_repo"),
        "challenger_progress": (
            f"{current.get('progress')}/{current.get('total')}"
            if current else None
        ),
        "challenger_mu_hat": current.get("mu_hat"),
        "dashboard_updated_at": dashboard.get("updated_at"),
    }
    return rec


def main() -> int:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        dash = fetch_dashboard()
        rec = build_record(dash)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
        rec = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "ok": False,
            "error": f"{type(e).__name__}: {e}",
        }
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(rec) + "\n")
    # Mirror to stderr for cron email visibility; keep stdout clean in case
    # someone wires this into a pipeline.
    print(json.dumps(rec), file=sys.stderr)
    return 0 if rec.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
