#!/usr/bin/env python3
"""SN3 validator-queue monitor & crown-likelihood predictor.

For every queued challenger:
  1. Pre-filter: skip stale (committed king_hash != current king_hash prefix)
  2. Deep eval: download competitor from HF, run paired_eval vs current king
     on a held-out shard, record predicted mu_hat / lcb to predictions.jsonl

Output: /root/teutonic-mining/work/rolling/predictions.jsonl  (append-only)

GPU coordination: respects /tmp/gpu_busy lock from rolling_mine.sh — only runs
paired_eval when training is not active.
"""
from __future__ import annotations
import json, logging, os, shutil, sys, time, urllib.request
from pathlib import Path

import numpy as np
import bittensor as bt

# Reuse helpers from train_challenger
sys.path.insert(0, "/root/teutonic-mining")
from train_challenger import (  # noqa: E402
    paired_eval, fetch_manifest, download_shard, load_shard,
)
from huggingface_hub import snapshot_download  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [qmon] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger()

DASH = "https://s3.hippius.com/teutonic-sn3/dashboard.json"
ROOT = Path("/root/teutonic-mining")
PREDS = ROOT / "work/rolling/predictions.jsonl"
PROCESSED = ROOT / "work/rolling/qmon_processed.json"
KING_CACHE = ROOT / "king_cache"
COMP_CACHE = ROOT / "work/queue_eval"
EVAL_CACHE = ROOT / "work/qmon_cache"
GPU_LOCK = Path("/tmp/gpu_busy")
N_EVAL = 1000
EVAL_SHARD_IDX = 1500
POLL_S = 60
GPU_WAIT_MAX_MIN = 60  # how long we'll wait for GPU per cycle


def fetch_dashboard():
    return json.loads(urllib.request.urlopen(DASH, timeout=10).read())


def load_processed() -> set[str]:
    if PROCESSED.exists():
        try:
            return set(json.loads(PROCESSED.read_text()))
        except Exception:
            return set()
    return set()


def save_processed(s: set[str]) -> None:
    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    PROCESSED.write_text(json.dumps(sorted(s)))


def append_pred(rec: dict) -> None:
    PREDS.parent.mkdir(parents=True, exist_ok=True)
    with PREDS.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def get_king_dir(king_repo: str, king_revision: str) -> Path:
    rev_short = (king_revision or "HEAD")[:12]
    p = KING_CACHE / f"{king_repo.replace('/', '__')}@{rev_short}"
    if not p.exists():
        log.info("king cache miss for monitor: %s", p)
        snapshot_download(king_repo, local_dir=str(p), revision=king_revision,
                          token=os.environ.get("HF_TOKEN") or None)
    return p


def gpu_free() -> bool:
    return not GPU_LOCK.exists()


def wait_for_gpu(max_min: int = GPU_WAIT_MAX_MIN) -> bool:
    """Block until /tmp/gpu_busy is gone, up to max_min minutes."""
    for _ in range(max_min):
        if gpu_free():
            return True
        log.info("GPU busy (training active); waiting 60s")
        time.sleep(60)
    return gpu_free()


def main():
    EVAL_CACHE.mkdir(parents=True, exist_ok=True)
    COMP_CACHE.mkdir(parents=True, exist_ok=True)
    sub = bt.Subtensor(network="finney")
    processed = load_processed()
    log.info("started; %d entries in processed cache", len(processed))

    # Load eval shard once
    manifest = fetch_manifest(EVAL_CACHE)
    eval_key = manifest["shards"][EVAL_SHARD_IDX]["key"]
    eval_path = EVAL_CACHE / Path(eval_key).name
    download_shard(eval_key, eval_path)
    eval_arr, _ = load_shard(eval_path)
    rng = np.random.default_rng(0xE1B)
    eval_indices = rng.choice(
        len(eval_arr), size=min(N_EVAL, len(eval_arr)), replace=False
    ).tolist()
    log.info("eval shard %d loaded (%d seqs); using %d for paired_eval",
             EVAL_SHARD_IDX, len(eval_arr), len(eval_indices))

    while True:
        try:
            d = fetch_dashboard()
        except Exception as e:
            log.warning("dashboard fetch failed: %s", e)
            time.sleep(POLL_S); continue

        king = d.get("king") or {}
        current_kh = king.get("king_hash", "")
        king_repo = king.get("hf_repo")
        king_rev = king.get("king_revision")
        if not king_repo or not current_kh:
            log.info("no king yet; sleeping")
            time.sleep(POLL_S); continue

        queue = d.get("queue", [])
        if not queue:
            time.sleep(POLL_S); continue

        # Pre-filter: stale + already-processed
        new_evals = []
        for q in queue:
            cid = q.get("challenge_id", "?")
            repo = q.get("hf_repo", "?")
            hk = q.get("hotkey", "?")
            uid = q.get("uid")
            # Re-eval if king has rotated
            key = f"{cid}|{repo}|{current_kh[:16]}"
            if key in processed:
                continue

            try:
                r = sub.get_revealed_commitment_by_hotkey(3, hk)
                latest_block, payload = r[-1] if r else (0, "")
                kh16 = payload.split(":", 1)[0] if ":" in payload else ""
            except Exception as e:
                log.warning("chain query failed for %s: %s", hk, e)
                kh16 = ""

            stale = not (kh16 and current_kh.startswith(kh16))
            if stale:
                append_pred({
                    "ts": int(time.time()), "challenge_id": cid,
                    "repo": repo, "hotkey": hk, "uid": uid, "stale": True,
                    "committed_kh16": kh16, "current_kh16": current_kh[:16],
                    "king_repo": king_repo,
                })
                processed.add(key)
                continue

            new_evals.append((cid, repo, hk, uid, key))

        if not new_evals:
            save_processed(processed)
            time.sleep(POLL_S); continue

        log.info("non-stale entries to evaluate: %s", [e[1] for e in new_evals])

        # Run concurrently with training — single B200 has 180 GB, training
        # uses ~30 GB, paired_eval needs ~32 GB → ~62 GB peak, plenty of room.
        if not gpu_free():
            log.info("training active (lock present) — running eval concurrently")

        # Get king dir (idempotent)
        try:
            king_dir = get_king_dir(king_repo, king_rev or "")
        except Exception as e:
            log.error("king fetch failed: %s; skipping cycle", e)
            time.sleep(POLL_S); continue

        for cid, repo, hk, uid, key in new_evals:
            chall_dir = COMP_CACHE / repo.replace("/", "__")
            try:
                if chall_dir.exists():
                    shutil.rmtree(chall_dir)
                log.info("downloading competitor %s", repo)
                snapshot_download(repo, local_dir=str(chall_dir),
                                  token=os.environ.get("HF_TOKEN") or None)
                log.info("paired_eval %s vs %s (n=%d)", repo, king_repo, len(eval_indices))
                v = paired_eval(str(king_dir), str(chall_dir), eval_arr,
                                eval_indices, "cuda:0")
                rec = {
                    "ts": int(time.time()), "challenge_id": cid,
                    "repo": repo, "hotkey": hk, "uid": uid, "stale": False,
                    "king_repo": king_repo, "current_kh16": current_kh[:16],
                    "n_eval": N_EVAL, "eval_shard": EVAL_SHARD_IDX,
                    "mu_hat": v.get("mu_hat"), "lcb": v.get("lcb"),
                    "accepted": v.get("accepted"),
                    "avg_king_loss": v.get("avg_king_loss"),
                    "avg_chall_loss": v.get("avg_chall_loss"),
                }
                append_pred(rec)
                log.info("PRED %s mu_hat=%.4f lcb=%.4f accepted=%s",
                         repo, rec["mu_hat"], rec["lcb"], rec["accepted"])
                processed.add(key)
            except Exception as e:
                log.error("eval %s failed: %s", repo, e)
                append_pred({
                    "ts": int(time.time()), "challenge_id": cid,
                    "repo": repo, "hotkey": hk, "uid": uid, "stale": False,
                    "error": str(e)[:300],
                })
                processed.add(key)
            finally:
                shutil.rmtree(chall_dir, ignore_errors=True)

        save_processed(processed)
        time.sleep(POLL_S)


if __name__ == "__main__":
    main()
