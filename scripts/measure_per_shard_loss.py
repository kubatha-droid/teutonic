#!/usr/bin/env python3
"""Per-shard loss matrix for teacher selection.

Computes mean per-sequence NLL for (current king, gemma-4-E4B, gemma-4-26B-A4B)
on 20 deterministic shards of the Teutonic-III v2 dataset.

Launch:
  source /root/env.sh && cd ~/teutonic && \
    .venv/bin/torchrun --nproc_per_node=8 scripts/measure_per_shard_loss.py

Output:
  /root/teutonic/shard_loss_matrix.json
"""
from __future__ import annotations

import datetime as _dt
import gc
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Optional

import numpy as np
import requests
import torch
import torch.distributed as dist
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from shard_loader import (  # noqa: E402
    InterleavedShardLoader,
    ShardPlaylist,
    fetch_manifest,
)

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

DASHBOARD_URL = "https://s3.hippius.com/teutonic-sn3/dashboard.json"
KING_SANITY_REFERENCE_EVAL = "eval-0282"     # challenge that crowned current king
KING_SANITY_MAX_DELTA = 0.1                  # nats

N_SHARDS = 20
N_SEQ_PER_SHARD = 5000
SEQ_LEN = 2048
MASTER_SEED = 42
TOTAL_SHARDS = 1992
BOS_ID = 2  # Gemma <bos>. Pretrained base Gemma4 requires BOS conditioning;
            # omitting it adds ~1 nat to E4B's loss. King (finetuned) is BOS-insensitive.

CACHE_DIR = "/root/teutonic/shards/shard_cache"
KING_LOCAL_DIR = "/root/teutonic/king_snapshot_for_matrix"
OUTPUT_JSON = "/root/teutonic/shard_loss_matrix.json"

MODEL_SPECS = [
    ("king",            None,                       "gemma4_text",  8),
    ("gemma4-e4b",      "google/gemma-4-E4B",       "gemma4",       8),
    ("gemma4-26b-a4b",  "google/gemma-4-26B-A4B",   "gemma4",       4),
]


def log(msg: str, rank: Optional[int] = None) -> None:
    r = rank if rank is not None else int(os.environ.get("RANK", "0"))
    ts = _dt.datetime.utcnow().strftime("%H:%M:%S")
    print(f"[{ts}][r{r}] {msg}", flush=True)


# --------------------------------------------------------------------------
# Dashboard / king lookup
# --------------------------------------------------------------------------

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
    if ref_loss is None:
        raise RuntimeError(
            f"Reference eval {KING_SANITY_REFERENCE_EVAL} not in dashboard history"
        )
    return {
        "hf_repo": king["hf_repo"],
        "king_revision": king["king_revision"],
        "king_hash": king["king_hash"],
        "reign_number": king["reign_number"],
        "reference_loss": ref_loss,
        "reference_eval": KING_SANITY_REFERENCE_EVAL,
    }


def download_king(king: dict, dest: Path) -> None:
    from huggingface_hub import snapshot_download

    dest.mkdir(parents=True, exist_ok=True)
    pinned_file = dest / "pinned_revision.txt"
    if pinned_file.exists() and pinned_file.read_text().strip() == king["king_revision"]:
        log(f"king already pinned at {dest}, skipping download")
        return
    log(f"downloading king {king['hf_repo']} @ {king['king_revision'][:10]} -> {dest}")
    snapshot_download(
        repo_id=king["hf_repo"],
        revision=king["king_revision"],
        local_dir=str(dest),
        allow_patterns=[
            "config.json", "*.safetensors", "tokenizer*",
            "special_tokens_map.json", "generation_config.json",
        ],
    )
    pinned_file.write_text(king["king_revision"] + "\n")


# --------------------------------------------------------------------------
# Deterministic shard selection & per-(shard, rank) seed
# --------------------------------------------------------------------------

def pick_shard_ids() -> list[int]:
    rng = np.random.default_rng(MASTER_SEED)
    return sorted(rng.choice(TOTAL_SHARDS, size=N_SHARDS, replace=False).tolist())


def shard_rank_seed(shard_id: int, rank: int) -> int:
    """Reproducible across processes; Python hash() is PYTHONHASHSEED-salted."""
    digest = hashlib.sha256(f"{shard_id}:{rank}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def sample_sequence_starts(n_tokens: int, shard_id: int, rank: int) -> np.ndarray:
    """Return N_SEQ_PER_SHARD non-overlapping start offsets in the shard,
    deterministic per (shard_id, rank)."""
    n_slots = n_tokens // SEQ_LEN
    if n_slots < N_SEQ_PER_SHARD:
        raise RuntimeError(
            f"shard {shard_id} has {n_slots} non-overlapping slots, need {N_SEQ_PER_SHARD}"
        )
    rng = np.random.default_rng(shard_rank_seed(shard_id, rank))
    perm = rng.permutation(n_slots)[:N_SEQ_PER_SHARD]
    return perm * SEQ_LEN


# --------------------------------------------------------------------------
# Shard loader wrapper
# --------------------------------------------------------------------------

def build_loader_for_downloads(
    shard_ids: list[int], manifest: dict, rank: int, world_size: int
) -> InterleavedShardLoader:
    """Minimal loader that does NOT eagerly populate a pool. We only use
    it for flock-serialized _download_shard and _shard_path."""
    token_counts = {
        int(s["key"].split("_")[-1].split(".")[0]): int(s["n_tokens"])
        for s in manifest["shards"]
    }
    # Build a playlist containing exactly the shards we care about, in sort order.
    # n_training = len(shard_ids), n_spare = 0 (no spare fallback needed for eval).
    playlist = ShardPlaylist(
        shard_order=list(shard_ids),
        n_training_shards=len(shard_ids),
        n_spare_shards=0,
        shard_token_counts={sid: token_counts[sid] for sid in shard_ids},
        seed=MASTER_SEED,
        target_tokens=sum(token_counts[sid] for sid in shard_ids),
        actual_tokens=sum(token_counts[sid] for sid in shard_ids),
        excluded_ids=[],
        generated_at=_dt.datetime.utcnow().isoformat(),
    )
    return InterleavedShardLoader(
        playlist=playlist,
        cache_dir=CACHE_DIR,
        manifest=manifest,
        seq_len=SEQ_LEN,
        n_concurrent_shards=0,
        prefetch_ahead=0,
        cache_retain=999,
        rank=rank,
        world_size=world_size,
        start_prefetch=False,
    )


# --------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------

def load_model(name: str, hf_id_or_path: str, arch: str, device: str):
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    t0 = time.time()
    if arch == "gemma4_text":
        model = AutoModelForCausalLM.from_pretrained(
            hf_id_or_path, torch_dtype=torch.bfloat16
        )
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            hf_id_or_path, torch_dtype=torch.bfloat16
        )
    model = model.to(device).eval()
    dt = time.time() - t0
    try:
        mem_gb = torch.cuda.memory_allocated(device) / 1e9
    except Exception:
        mem_gb = -1.0
    log(f"loaded {name} in {dt:.1f}s, cuda_mem={mem_gb:.2f} GB")
    return model, dt


def unload_model(model) -> None:
    del model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


# --------------------------------------------------------------------------
# Forward / loss
# --------------------------------------------------------------------------

def forward_logits(model, input_ids: torch.Tensor) -> torch.Tensor:
    """Works for both Gemma4ForCausalLM and Gemma4ForConditionalGeneration.
    For the multimodal wrapper we pass text only (no pixel_values)."""
    out = model(input_ids=input_ids)
    logits = getattr(out, "logits", None)
    if logits is None:
        raise RuntimeError(f"model output has no .logits; keys={list(out.keys())}")
    return logits


@torch.no_grad()
def compute_shard_loss(
    model, sequences: torch.Tensor, batch_size: int, device: str,
    oom_min_bs: int = 1,
) -> tuple[float, int]:
    """Mean per-sequence NLL across the given sequences.
    Returns (mean_loss, final_batch_size_used)."""
    n = sequences.size(0)
    bs = batch_size
    per_seq_losses: list[torch.Tensor] = []
    i = 0
    while i < n:
        try:
            raw = sequences[i:i + bs].to(device, non_blocking=True)
            bos = torch.full(
                (raw.size(0), 1), BOS_ID, dtype=raw.dtype, device=device
            )
            input_ids = torch.cat([bos, raw[:, :-1]], dim=1)     # [B, 2048]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = forward_logits(model, input_ids)
            V = logits.size(-1)
            shift_logits = logits[:, :-1, :].float()              # [B, 2047, V]
            shift_labels = raw[:, :-1]                            # [B, 2047]
            per_tok = F.cross_entropy(
                shift_logits.reshape(-1, V),
                shift_labels.reshape(-1),
                reduction="none",
            ).view(shift_labels.shape)
            per_seq_losses.append(per_tok.mean(dim=1).cpu())
            i += bs
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs <= oom_min_bs:
                raise
            bs = max(bs // 2, oom_min_bs)
            log(f"OOM at batch={raw.size(0)}, shrinking to bs={bs}")
    return float(torch.cat(per_seq_losses).mean().item()), bs


# --------------------------------------------------------------------------
# Dry forward
# --------------------------------------------------------------------------

def dry_forward_check(model, device: str, label: str) -> None:
    """Two-sequence forward to confirm text-only path works."""
    ids = torch.randint(0, 1000, (2, 64), device=device, dtype=torch.long)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = forward_logits(model, ids)
    if logits.dim() != 3 or logits.size(0) != 2 or logits.size(1) != 64:
        raise RuntimeError(
            f"dry_forward {label}: unexpected logits shape {tuple(logits.shape)}"
        )
    log(f"dry forward {label}: OK, logits={tuple(logits.shape)}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main() -> None:
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = f"cuda:{local_rank}"
    torch.cuda.set_device(device)

    dist.init_process_group(backend="nccl")

    t_total0 = time.time()
    timings: dict = {"rank": rank}

    # ---- rank 0: preflight ------------------------------------------------
    if rank == 0:
        log("=" * 72)
        log("Per-shard loss matrix — preflight")
        log("=" * 72)

    # Fetch manifest and dashboard (all ranks independently — small JSONs).
    manifest = fetch_manifest()
    king = fetch_king_info()
    shard_ids = pick_shard_ids()
    if rank == 0:
        log(f"manifest: {manifest.get('total_shards')} shards")
        log(f"king: {king['hf_repo']} @ {king['king_revision'][:10]} "
            f"(reign #{king['reign_number']})")
        log(f"sanity reference: {king['reference_eval']} "
            f"avg_challenger_loss={king['reference_loss']:.4f}")
        log(f"chosen shards: {shard_ids}")

    # ---- rank 0 downloads king, others wait ------------------------------
    king_dir = Path(KING_LOCAL_DIR)
    if rank == 0:
        t0 = time.time()
        download_king(king, king_dir)
        timings["download_king_s"] = time.time() - t0
    dist.barrier()

    # ---- per-rank shard plan --------------------------------------------
    my_shards = shard_ids[rank::world_size]
    log(f"my shards: {my_shards}")

    # ---- shard downloads (flock-serialized across ranks) ----------------
    t0 = time.time()
    loader = build_loader_for_downloads(shard_ids, manifest, rank, world_size)
    for sid in my_shards:
        loader._download_shard(sid)  # noqa: SLF001 — reuse-don't-reimplement
    timings["download_shards_s"] = time.time() - t0
    log(f"shard download complete in {timings['download_shards_s']:.1f}s")

    # ---- precompute sequence tensors per shard ---------------------------
    t0 = time.time()
    per_shard_seqs: dict[int, torch.Tensor] = {}
    for sid in my_shards:
        arr = np.load(str(loader._shard_path(sid)), mmap_mode="r")  # noqa: SLF001
        starts = sample_sequence_starts(len(arr), sid, rank)
        # Pull 5000 × 2048 int32 → int64 on CPU. ~5000 * 2048 * 8 B ≈ 80 MB, fine.
        idx = np.empty((len(starts), SEQ_LEN), dtype=np.int64)
        for row, s in enumerate(starts):
            idx[row] = arr[s:s + SEQ_LEN]
        per_shard_seqs[sid] = torch.from_numpy(idx).contiguous()
        log(f"shard {sid}: prepared {len(starts)} sequences")
    timings["prepare_sequences_s"] = time.time() - t0

    # ---- load king + dry forward ----------------------------------------
    t0 = time.time()
    king_model, king_load_s = load_model("king", str(king_dir), "gemma4_text", device)
    timings["load_king_s"] = king_load_s
    dry_forward_check(king_model, device, "king")

    # ---- load E4B + dry forward -----------------------------------------
    e4b_model, e4b_load_s = load_model(
        "gemma4-e4b", "google/gemma-4-E4B", "gemma4", device,
    )
    timings["load_e4b_s"] = e4b_load_s
    dry_forward_check(e4b_model, device, "gemma4-e4b")

    # ---- load 26B-A4B (may require later unloading if OOM at bs=1) ------
    a4b_model, a4b_load_s = load_model(
        "gemma4-26b-a4b", "google/gemma-4-26B-A4B", "gemma4", device,
    )
    timings["load_a4b_s"] = a4b_load_s

    log(f"all models resident; cuda_mem={torch.cuda.memory_allocated(device)/1e9:.1f} GB")
    timings["load_total_s"] = time.time() - t0

    # ---- measurement loop -----------------------------------------------
    results: dict[int, dict[str, float]] = {sid: {} for sid in my_shards}
    oom_events: list[dict] = []
    infer_timings: dict[str, float] = {"king": 0.0, "gemma4-e4b": 0.0, "gemma4-26b-a4b": 0.0}

    def run_model(name: str, model, default_bs: int) -> None:
        nonlocal a4b_model, king_model, e4b_model
        for sid in my_shards:
            t_s = time.time()
            try:
                mean_loss, used_bs = compute_shard_loss(
                    model, per_shard_seqs[sid], default_bs, device,
                )
            except torch.cuda.OutOfMemoryError:
                if name != "gemma4-26b-a4b":
                    raise
                log("gemma4-26b-a4b OOM at bs=1 — unloading king+E4B and retrying")
                oom_events.append({"model": name, "shard": sid, "action": "unload_peers"})
                del king_model
                del e4b_model
                king_model = None
                e4b_model = None
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                mean_loss, used_bs = compute_shard_loss(
                    model, per_shard_seqs[sid], default_bs, device, oom_min_bs=1,
                )
            dt = time.time() - t_s
            infer_timings[name] += dt
            results[sid][name] = mean_loss
            log(f"shard {sid:4d}  {name:>15s}  loss={mean_loss:.4f}  "
                f"bs={used_bs}  ({dt:.1f}s)")

    # King first (sanity-gate early).
    run_model("king", king_model, MODEL_SPECS[0][3])
    # Local sanity check on this rank — only rank 0 makes the gate decision
    # after gather, but any rank wildly off indicates trouble.
    if king_model is not None:
        unload_peer_later = False  # just a placeholder

    run_model("gemma4-e4b", e4b_model, MODEL_SPECS[1][3])
    run_model("gemma4-26b-a4b", a4b_model, MODEL_SPECS[2][3])

    # ---- write per-rank insurance snapshot -------------------------------
    rank_out = {
        "rank": rank,
        "shards": results,
        "oom_events": oom_events,
        "timings": timings | {"infer_" + k + "_s": v for k, v in infer_timings.items()},
    }
    Path(f"/root/teutonic/shard_loss_matrix.rank{rank}.json").write_text(
        json.dumps(rank_out, indent=2)
    )

    # ---- gather to rank 0 -----------------------------------------------
    gathered = [None] * world_size
    dist.all_gather_object(gathered, rank_out)

    if rank == 0:
        per_shard: dict[str, dict[str, float]] = {}
        all_oom: list[dict] = []
        for g in gathered:
            all_oom.extend(g["oom_events"])
            for sid, losses in g["shards"].items():
                per_shard[str(sid)] = losses

        # Summary math
        model_names = ["king", "gemma4-e4b", "gemma4-26b-a4b"]
        per_model = {name: np.array([per_shard[str(sid)][name] for sid in shard_ids])
                     for name in model_names}
        per_model_summary = {
            name: {
                "mean": float(arr.mean()),
                "std":  float(arr.std()),
                "min":  float(arr.min()),
                "max":  float(arr.max()),
                "n_shards": int(arr.size),
            }
            for name, arr in per_model.items()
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

        out = {
            "meta": {
                "timestamp": _dt.datetime.utcnow().isoformat() + "Z",
                "shard_ids": shard_ids,
                "sequences_per_shard": N_SEQ_PER_SHARD,
                "seq_len": SEQ_LEN,
                "seed": MASTER_SEED,
                "bos_prepend": True,
                "bos_id": BOS_ID,
                "king_repo": king["hf_repo"],
                "king_revision": king["king_revision"],
                "king_hash": king["king_hash"],
                "king_reference_eval": king["reference_eval"],
                "king_reference_loss": king["reference_loss"],
                "total_wall_time_s": time.time() - t_total0,
                "oom_events": all_oom,
            },
            "per_shard": per_shard,
            "per_model_summary": per_model_summary,
            "king_vs_teacher_gap": king_vs_teacher,
        }
        Path(OUTPUT_JSON).write_text(json.dumps(out, indent=2))

        # Sanity gates
        king_mean = per_model_summary["king"]["mean"]
        ref = king["reference_loss"]
        delta = abs(king_mean - ref)
        gate1_pass = delta <= KING_SANITY_MAX_DELTA
        gate2_pass = all(
            per_model_summary[t]["mean"] < king_mean
            for t in ("gemma4-e4b", "gemma4-26b-a4b")
        )

        log("=" * 72)
        log(f"Sanity gate 1 (king vs {king['reference_eval']}={ref:.4f}): "
            f"king_mean={king_mean:.4f}  delta={delta:.4f}  "
            f"{'PASS' if gate1_pass else 'FAIL'}")
        log(f"Sanity gate 2 (teachers below king): "
            f"{'PASS' if gate2_pass else 'FAIL'}")
        log("=" * 72)

        # One-paragraph summary
        e4b = per_model_summary["gemma4-e4b"]
        a4b = per_model_summary["gemma4-26b-a4b"]
        recommended = min(
            [("gemma4-e4b", e4b["mean"]), ("gemma4-26b-a4b", a4b["mean"])],
            key=lambda x: x[1],
        )[0]
        print()
        print("=== SUMMARY ===")
        print(
            f"King ({king['hf_repo']} @ {king['king_revision'][:7]}): "
            f"mean={king_mean:.4f} ± {per_model_summary['king']['std']:.4f} "
            f"[min={per_model_summary['king']['min']:.4f}, "
            f"max={per_model_summary['king']['max']:.4f}] over "
            f"{per_model_summary['king']['n_shards']} shards. "
            f"gemma4-E4B: mean={e4b['mean']:.4f} ± {e4b['std']:.4f} "
            f"(gap {king_vs_teacher['gemma4-e4b']['mean_gap']:+.4f} nats, "
            f"wins {king_vs_teacher['gemma4-e4b']['per_shard_win_rate']:.0%} of shards). "
            f"gemma4-26B-A4B: mean={a4b['mean']:.4f} ± {a4b['std']:.4f} "
            f"(gap {king_vs_teacher['gemma4-26b-a4b']['mean_gap']:+.4f} nats, "
            f"wins {king_vs_teacher['gemma4-26b-a4b']['per_shard_win_rate']:.0%} of shards). "
            f"Sanity gate 1: {'PASS' if gate1_pass else 'FAIL'} "
            f"(|king_mean - {ref:.4f}| = {delta:.4f}, threshold {KING_SANITY_MAX_DELTA}). "
            f"Sanity gate 2: {'PASS' if gate2_pass else 'FAIL'}. "
            f"Recommended teacher: {recommended}. "
            f"Wall clock: {out['meta']['total_wall_time_s']:.0f}s."
        )

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
