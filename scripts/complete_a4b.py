#!/usr/bin/env python3
"""Single-process, single-GPU A4B loss measurement for one shard.

Recovers the 4 A4B results lost when the main-run NCCL watchdog fired
3 minutes before completion. Preserves exact determinism with the main
script: same seed, same BOS-prepend, same 5000 sequences.

Launch (4 shards in parallel, one per GPU):
  for i,sid in enumerate(1562 1671 1698 1935):
      CUDA_VISIBLE_DEVICES=$i python scripts/complete_a4b.py $sid /root/teutonic/a4b_complete_$sid.json &
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SEQ_LEN = 2048
N_SEQ_PER_SHARD = 5000
BOS_ID = 2
BATCH_SIZE = 4
MASTER_SEED = 42
TOTAL_SHARDS = 1992
WORLD_SIZE = 8  # must match main run


def rank_for_shard(shard_id: int) -> int:
    ids = sorted(np.random.default_rng(MASTER_SEED).choice(
        TOTAL_SHARDS, size=20, replace=False).tolist())
    pos = ids.index(shard_id)
    return pos % WORLD_SIZE


def seed_for(shard_id: int, rank: int) -> int:
    d = hashlib.sha256(f"{shard_id}:{rank}".encode()).digest()
    return int.from_bytes(d[:4], "big")


def main() -> None:
    shard_id = int(sys.argv[1])
    outfile = Path(sys.argv[2])
    rank_main = rank_for_shard(shard_id)
    print(f"shard {shard_id} was assigned to rank {rank_main} in main run")

    device = "cuda:0"
    torch.cuda.set_device(device)

    arr = np.load(
        f"/root/teutonic/shards/shard_cache/shard_{shard_id:06d}.npy",
        mmap_mode="r",
    )
    n_slots = len(arr) // SEQ_LEN
    rng = np.random.default_rng(seed_for(shard_id, rank_main))
    starts = rng.permutation(n_slots)[:N_SEQ_PER_SHARD] * SEQ_LEN
    idx = np.empty((N_SEQ_PER_SHARD, SEQ_LEN), dtype=np.int64)
    for row, s in enumerate(starts):
        idx[row] = arr[s:s + SEQ_LEN]
    seqs = torch.from_numpy(idx).contiguous()
    print(f"prepared {N_SEQ_PER_SHARD} sequences")

    from transformers import AutoModelForImageTextToText
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(
        "google/gemma-4-26B-A4B", torch_dtype=torch.bfloat16
    ).to(device).eval()
    print(f"A4B loaded in {time.time()-t0:.1f}s, "
          f"mem={torch.cuda.memory_allocated(device)/1e9:.1f} GB")

    per_seq_losses = []
    t0 = time.time()
    with torch.no_grad():
        i = 0
        while i < N_SEQ_PER_SHARD:
            raw = seqs[i:i + BATCH_SIZE].to(device, non_blocking=True)
            bos = torch.full(
                (raw.size(0), 1), BOS_ID, dtype=raw.dtype, device=device
            )
            input_ids = torch.cat([bos, raw[:, :-1]], dim=1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=input_ids).logits
            V = logits.size(-1)
            shift_logits = logits[:, :-1, :].float()
            shift_labels = raw[:, :-1]
            per_tok = F.cross_entropy(
                shift_logits.reshape(-1, V),
                shift_labels.reshape(-1),
                reduction="none",
            ).view(shift_labels.shape)
            per_seq_losses.append(per_tok.mean(dim=1).cpu())
            i += BATCH_SIZE
    mean_loss = float(torch.cat(per_seq_losses).mean().item())
    dt = time.time() - t0
    print(f"shard {shard_id} A4B loss = {mean_loss:.4f}  ({dt:.1f}s)")

    outfile.write_text(json.dumps({
        "shard_id": shard_id,
        "rank_main": rank_main,
        "gemma4-26b-a4b": mean_loss,
        "wall_s": dt,
    }, indent=2))
    print(f"wrote {outfile}")


if __name__ == "__main__":
    main()
