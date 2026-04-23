#!/usr/bin/env python3
"""Assemble the final shard_loss_matrix.json from:
  - /root/teutonic/shard_loss_matrix.log  (all king + all E4B + 16 A4B)
  - /root/teutonic/a4b_complete_<SID>.json  (the 4 missing A4B results)
  - dashboard for king metadata and reference loss
"""
from __future__ import annotations

import datetime as dt
import json
import re
import sys
from pathlib import Path

import numpy as np
import requests

DASHBOARD_URL = "https://s3.hippius.com/teutonic-sn3/dashboard.json"
KING_SANITY_REFERENCE_EVAL = "eval-0282"
KING_SANITY_MAX_DELTA = 0.1
MASTER_SEED = 42
TOTAL_SHARDS = 1992
N_SHARDS = 20
OUTPUT_JSON = "/root/teutonic/shard_loss_matrix.json"
LOG_PATH = "/root/teutonic/shard_loss_matrix.log"

LOSS_RE = re.compile(
    r"\] shard\s+(\d+)\s+(king|gemma4-e4b|gemma4-26b-a4b)\s+loss=([0-9.]+)"
)


def shard_ids() -> list[int]:
    return sorted(np.random.default_rng(MASTER_SEED)
                  .choice(TOTAL_SHARDS, size=N_SHARDS, replace=False).tolist())


def parse_log(path: str) -> dict[int, dict[str, float]]:
    out: dict[int, dict[str, float]] = {}
    for line in Path(path).read_text().splitlines():
        m = LOSS_RE.search(line)
        if not m:
            continue
        sid = int(m.group(1))
        model = m.group(2)
        loss = float(m.group(3))
        out.setdefault(sid, {})[model] = loss
    return out


def load_completion_jsons(shard_ids_missing: list[int]) -> dict[int, float]:
    results = {}
    for sid in shard_ids_missing:
        path = Path(f"/root/teutonic/a4b_complete_{sid}.json")
        if not path.exists():
            raise RuntimeError(f"missing {path}")
        data = json.loads(path.read_text())
        results[sid] = data["gemma4-26b-a4b"]
    return results


def fetch_king_info() -> dict:
    r = requests.get(DASHBOARD_URL, timeout=60)
    r.raise_for_status()
    d = r.json()
    king = d["king"]
    ref_loss = None
    for h in d["history"]:
        if h.get("challenge_id") == KING_SANITY_REFERENCE_EVAL:
            ref_loss = float(h["avg_challenger_loss"])
            break
    return {
        "hf_repo": king["hf_repo"],
        "king_revision": king["king_revision"],
        "king_hash": king["king_hash"],
        "reference_loss": ref_loss,
        "reference_eval": KING_SANITY_REFERENCE_EVAL,
    }


def main() -> None:
    ids = shard_ids()
    log_results = parse_log(LOG_PATH)

    # Identify missing A4B shards and merge completion data.
    missing_a4b = [
        sid for sid in ids
        if "gemma4-26b-a4b" not in log_results.get(sid, {})
    ]
    print(f"missing A4B shards before merge: {missing_a4b}")
    if missing_a4b:
        comp = load_completion_jsons(missing_a4b)
        for sid, loss in comp.items():
            log_results.setdefault(sid, {})["gemma4-26b-a4b"] = loss

    # Validate completeness.
    model_names = ["king", "gemma4-e4b", "gemma4-26b-a4b"]
    for sid in ids:
        for m in model_names:
            if m not in log_results.get(sid, {}):
                raise RuntimeError(f"still missing {m} for shard {sid}")

    # Build per_model arrays.
    per_model = {
        m: np.array([log_results[sid][m] for sid in ids]) for m in model_names
    }
    per_model_summary = {
        m: {
            "mean": float(arr.mean()),
            "std":  float(arr.std()),
            "min":  float(arr.min()),
            "max":  float(arr.max()),
            "n_shards": int(arr.size),
        }
        for m, arr in per_model.items()
    }
    king_arr = per_model["king"]
    king_vs_teacher = {}
    for teacher in ("gemma4-e4b", "gemma4-26b-a4b"):
        gap = king_arr - per_model[teacher]
        king_vs_teacher[teacher] = {
            "mean_gap": float(gap.mean()),
            "std":      float(gap.std()),
            "per_shard_win_rate": float((gap > 0).mean()),
        }

    king = fetch_king_info()
    out = {
        "meta": {
            "timestamp": dt.datetime.utcnow().isoformat() + "Z",
            "shard_ids": ids,
            "sequences_per_shard": 5000,
            "seq_len": 2048,
            "seed": MASTER_SEED,
            "bos_prepend": True,
            "bos_id": 2,
            "king_repo": king["hf_repo"],
            "king_revision": king["king_revision"],
            "king_hash": king["king_hash"],
            "king_reference_eval": king["reference_eval"],
            "king_reference_loss": king["reference_loss"],
            "note": (
                "Main torchrun hit NCCL watchdog timeout in dist.all_gather_object "
                "3 min before completion; 16 A4B results captured from rank JSONs/log; "
                "4 remaining A4B shards (1562, 1671, 1698, 1935) re-measured via "
                "single-GPU complete_a4b.py with identical seeds/BOS handling. "
                "All king + E4B values from original run."
            ),
        },
        "per_shard": {str(sid): log_results[sid] for sid in ids},
        "per_model_summary": per_model_summary,
        "king_vs_teacher_gap": king_vs_teacher,
    }
    Path(OUTPUT_JSON).write_text(json.dumps(out, indent=2))

    king_mean = per_model_summary["king"]["mean"]
    ref = king["reference_loss"]
    delta = abs(king_mean - ref)
    gate1 = delta <= KING_SANITY_MAX_DELTA
    gate2 = all(per_model_summary[t]["mean"] < king_mean
                for t in ("gemma4-e4b", "gemma4-26b-a4b"))

    e4b_s = per_model_summary["gemma4-e4b"]
    a4b_s = per_model_summary["gemma4-26b-a4b"]
    recommended = min(
        [("gemma4-e4b", e4b_s["mean"]), ("gemma4-26b-a4b", a4b_s["mean"])],
        key=lambda x: x[1],
    )[0]
    print()
    print("=" * 72)
    print(f"sanity gate 1 (king vs {king['reference_eval']}={ref:.4f}): "
          f"king_mean={king_mean:.4f}  delta={delta:.4f}  "
          f"{'PASS' if gate1 else 'FAIL'}")
    print(f"sanity gate 2 (teachers below king): {'PASS' if gate2 else 'FAIL'}")
    print("=" * 72)
    print()
    print("=== SUMMARY ===")
    print(
        f"King ({king['hf_repo']} @ {king['king_revision'][:7]}): "
        f"mean={king_mean:.4f} ± {per_model_summary['king']['std']:.4f} "
        f"[min={per_model_summary['king']['min']:.4f}, "
        f"max={per_model_summary['king']['max']:.4f}] over "
        f"{per_model_summary['king']['n_shards']} shards. "
        f"gemma4-E4B: mean={e4b_s['mean']:.4f} ± {e4b_s['std']:.4f} "
        f"(gap {king_vs_teacher['gemma4-e4b']['mean_gap']:+.4f} nats, "
        f"wins {king_vs_teacher['gemma4-e4b']['per_shard_win_rate']:.0%} of shards). "
        f"gemma4-26B-A4B: mean={a4b_s['mean']:.4f} ± {a4b_s['std']:.4f} "
        f"(gap {king_vs_teacher['gemma4-26b-a4b']['mean_gap']:+.4f} nats, "
        f"wins {king_vs_teacher['gemma4-26b-a4b']['per_shard_win_rate']:.0%} of shards). "
        f"Sanity gate 1: {'PASS' if gate1 else 'FAIL'} "
        f"(|king_mean - {ref:.4f}| = {delta:.4f}, threshold {KING_SANITY_MAX_DELTA}). "
        f"Sanity gate 2: {'PASS' if gate2 else 'FAIL'}. "
        f"Recommended teacher: {recommended}."
    )


if __name__ == "__main__":
    main()
