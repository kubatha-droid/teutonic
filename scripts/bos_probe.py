#!/usr/bin/env python3
"""BOS-prepend probe to diagnose whether the main measurement under-measures
E4B vs king by a BOS-handling bug. Reuses the (shard_id=399, rank=4) seed
from the main run; samples 500 sequences; runs each model twice:
  (a) raw ids (current main-measurement behavior)
  (b) BOS (id 2) prepended, truncated to 2048
Reports deltas. If E4B delta > 0.2 and king delta < 0.05 => BOS bug.
"""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

SHARD_ID = 399
RANK = 4
N_SEQ = 500
SEQ_LEN = 2048
BOS_ID = 2
BATCH_SIZE = 4

SHARD_PATH = f"/root/teutonic/shards/shard_cache/shard_{SHARD_ID:06d}.npy"
KING_LOCAL_DIR = "/root/teutonic/king_snapshot_for_matrix"


def seed_for(shard_id: int, rank: int) -> int:
    digest = hashlib.sha256(f"{shard_id}:{rank}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def sample_starts(n_tokens: int, shard_id: int, rank: int, n: int) -> np.ndarray:
    n_slots = n_tokens // SEQ_LEN
    rng = np.random.default_rng(seed_for(shard_id, rank))
    # Must match main run exactly: first N_SEQ_PER_SHARD (=5000) of the permutation
    # are used there; we take the FIRST n of that same permutation => subset of those.
    perm = rng.permutation(n_slots)[:n]
    return perm * SEQ_LEN


@torch.no_grad()
def loss_over_sequences(model, seqs_raw: torch.Tensor, bos_prepend: bool,
                        device: str, bs: int) -> float:
    """Compute mean per-sequence NLL.
    - bos_prepend=False: seqs_raw as-is, labels = input_ids[1:].
    - bos_prepend=True:  input_ids = [BOS] + seqs_raw[:-1], labels = seqs_raw
      (so labels match the raw case exactly; only the *conditioning prefix*
       changes, not the targets)."""
    n = seqs_raw.size(0)
    losses = []
    for i in range(0, n, bs):
        raw = seqs_raw[i:i + bs].to(device, non_blocking=True)
        if bos_prepend:
            bos = torch.full((raw.size(0), 1), BOS_ID, dtype=raw.dtype, device=device)
            input_ids = torch.cat([bos, raw[:, :-1]], dim=1)   # [B, 2048]
            labels = raw                                        # [B, 2048]
        else:
            input_ids = raw
            labels = raw
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=input_ids).logits
        V = logits.size(-1)
        if bos_prepend:
            # shift labels: predict raw[t] from input_ids[t] for t=0..2047
            # i.e. label at position t is labels[:, t], logit at position t.
            # Use all 2048 positions; matches main run's labels count per seq
            # (main uses 2047 labels; this uses 2048 — reducing by last position
            # to make per-seq-length identical between variants).
            shift_logits = logits[:, :-1, :].float()
            shift_labels = labels[:, :-1]
        else:
            shift_logits = logits[:, :-1, :].float()
            shift_labels = labels[:, 1:]
        per_tok = F.cross_entropy(
            shift_logits.reshape(-1, V),
            shift_labels.reshape(-1),
            reduction="none",
        ).view(shift_labels.shape)
        losses.append(per_tok.mean(dim=1).cpu())
    return float(torch.cat(losses).mean().item())


def main() -> None:
    device = "cuda:0"
    torch.cuda.set_device(device)

    arr = np.load(SHARD_PATH, mmap_mode="r")
    starts = sample_starts(len(arr), SHARD_ID, RANK, N_SEQ)
    idx = np.empty((len(starts), SEQ_LEN), dtype=np.int64)
    for row, s in enumerate(starts):
        idx[row] = arr[s:s + SEQ_LEN]
    seqs = torch.from_numpy(idx).contiguous()
    print(f"prepared {len(starts)} sequences from shard {SHARD_ID}, "
          f"rank {RANK} seed")

    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    # --- king ---
    t0 = time.time()
    king = AutoModelForCausalLM.from_pretrained(
        KING_LOCAL_DIR, torch_dtype=torch.bfloat16
    ).to(device).eval()
    print(f"king loaded in {time.time()-t0:.1f}s, "
          f"cuda_mem={torch.cuda.memory_allocated(device)/1e9:.1f} GB")

    t0 = time.time()
    king_raw = loss_over_sequences(king, seqs, False, device, BATCH_SIZE)
    print(f"king raw  : {king_raw:.4f}  ({time.time()-t0:.1f}s)")
    t0 = time.time()
    king_bos = loss_over_sequences(king, seqs, True, device, BATCH_SIZE)
    print(f"king <bos>: {king_bos:.4f}  ({time.time()-t0:.1f}s)")

    del king
    import gc; gc.collect()
    torch.cuda.empty_cache()

    # --- E4B ---
    t0 = time.time()
    e4b = AutoModelForImageTextToText.from_pretrained(
        "google/gemma-4-E4B", torch_dtype=torch.bfloat16
    ).to(device).eval()
    print(f"E4B loaded in {time.time()-t0:.1f}s, "
          f"cuda_mem={torch.cuda.memory_allocated(device)/1e9:.1f} GB")

    t0 = time.time()
    e4b_raw = loss_over_sequences(e4b, seqs, False, device, BATCH_SIZE)
    print(f"E4B raw  : {e4b_raw:.4f}  ({time.time()-t0:.1f}s)")
    t0 = time.time()
    e4b_bos = loss_over_sequences(e4b, seqs, True, device, BATCH_SIZE)
    print(f"E4B <bos>: {e4b_bos:.4f}  ({time.time()-t0:.1f}s)")

    king_drop = king_raw - king_bos
    e4b_drop = e4b_raw - e4b_bos
    print()
    print("=== RESULT ===")
    print(f"shard {SHARD_ID}, 500 sequences, bs={BATCH_SIZE}")
    print(f"           raw     <bos>    drop (raw - bos)")
    print(f"king     {king_raw:.4f}  {king_bos:.4f}  {king_drop:+.4f}")
    print(f"E4B      {e4b_raw:.4f}  {e4b_bos:.4f}  {e4b_drop:+.4f}")
    print()
    if e4b_drop > 0.2 and king_drop < 0.05:
        print("VERDICT: LIKELY BOS BUG — E4B drops significantly with BOS while "
              "king does not. Main measurement under-estimates E4B. RE-RUN NEEDED.")
    elif abs(e4b_drop - king_drop) < 0.05:
        print("VERDICT: NO BOS BUG — both models behave similarly. The 3.46 "
              "E4B reading is GENUINE. Distribution-mismatch is the real story.")
    else:
        print(f"VERDICT: AMBIGUOUS — e4b_drop={e4b_drop:.4f}, "
              f"king_drop={king_drop:.4f}. Neither condition clean, inspect manually.")


if __name__ == "__main__":
    main()
