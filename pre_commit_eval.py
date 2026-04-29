#!/usr/bin/env python3
"""Re-evaluate a merged candidate vs the CURRENT king (which may differ from
the king we trained against if king has rotated). Used before chain commit
so the operator's approval is based on honest numbers.

Output: --output (a JSON file with fresh mu_hat, lcb, accepted, plus current
king metadata for downstream use).
"""
from __future__ import annotations
import argparse, json, logging, os, sys, urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, "/root/teutonic-mining")
from train_challenger import (  # noqa: E402
    paired_eval, fetch_manifest, download_shard, load_shard,
)
from huggingface_hub import snapshot_download  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [pre_commit] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger()

DASH = "https://s3.hippius.com/teutonic-sn3/dashboard.json"
KING_CACHE = Path("/root/teutonic-mining/king_cache")
EVAL_CACHE = Path("/root/teutonic-mining/work/qmon_cache")


def fetch_king_meta() -> dict:
    return json.loads(urllib.request.urlopen(DASH, timeout=10).read())["king"]


def get_king_dir(king_repo: str, king_revision: str) -> Path:
    KING_CACHE.mkdir(parents=True, exist_ok=True)
    rev_short = (king_revision or "HEAD")[:12]
    p = KING_CACHE / f"{king_repo.replace('/', '__')}@{rev_short}"
    if not p.exists():
        log.info("king cache miss; snapshot_download %s @ %s", king_repo, rev_short)
        snapshot_download(king_repo, local_dir=str(p), revision=king_revision,
                          token=os.environ.get("HF_TOKEN") or None)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged-dir", required=True,
                    help="Path to the merged candidate model")
    ap.add_argument("--output", required=True,
                    help="Where to write fresh_verdict.json")
    ap.add_argument("--n-eval", type=int, default=1500)
    ap.add_argument("--eval-shard-idx", type=int, default=1700,
                    help="Held-out shard for fresh eval (different from training/qmon)")
    args = ap.parse_args()

    if not Path(args.merged_dir).exists():
        log.error("merged dir not found: %s", args.merged_dir)
        sys.exit(2)

    k = fetch_king_meta()
    log.info("current king: %s @ %s  hash[:16]=%s",
             k["hf_repo"], (k.get("king_revision") or "")[:12], k["king_hash"][:16])
    king_dir = get_king_dir(k["hf_repo"], k.get("king_revision") or "")

    EVAL_CACHE.mkdir(parents=True, exist_ok=True)
    manifest = fetch_manifest(EVAL_CACHE)
    eval_key = manifest["shards"][args.eval_shard_idx]["key"]
    eval_path = EVAL_CACHE / Path(eval_key).name
    download_shard(eval_key, eval_path)
    eval_arr, _ = load_shard(eval_path)
    rng = np.random.default_rng(0xE1C)  # distinct seed from training/qmon
    eval_indices = rng.choice(
        len(eval_arr), size=min(args.n_eval, len(eval_arr)), replace=False
    ).tolist()
    log.info("fresh eval: shard=%d n=%d on %s vs %s",
             args.eval_shard_idx, len(eval_indices), args.merged_dir, king_dir)

    v = paired_eval(str(king_dir), str(args.merged_dir), eval_arr,
                    eval_indices, "cuda:0")

    out = {
        "current_king_repo": k["hf_repo"],
        "current_king_revision": k.get("king_revision"),
        "current_king_hash": k["king_hash"],
        "current_king_reign": k.get("reign_number"),
        "n_eval": args.n_eval,
        "eval_shard": args.eval_shard_idx,
        "mu_hat": v.get("mu_hat"),
        "lcb": v.get("lcb"),
        "delta": v.get("delta"),
        "alpha": v.get("alpha"),
        "accepted": v.get("accepted"),
        "avg_king_loss": v.get("avg_king_loss"),
        "avg_chall_loss": v.get("avg_chall_loss"),
    }
    Path(args.output).write_text(json.dumps(out, indent=2))
    log.info("FRESH mu_hat=%.4f lcb=%.4f accepted=%s  ->  %s",
             out["mu_hat"], out["lcb"], out["accepted"], args.output)


if __name__ == "__main__":
    main()
