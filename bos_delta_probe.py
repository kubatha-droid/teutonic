#!/usr/bin/env python3
"""BOS-delta probe — produces validator-comparable student/king losses
with and without BOS prepend on the same shard/same indices.

Runs after the 500M submission save. Uses the validator's sampling
algorithm (eval_torch.py) for reproducibility.

Output:
  student_no_bos  — what the validator will measure
  student_with_bos — what our training-time metrics reflect
  king_no_bos      — sanity check vs validator's 2.85
  king_with_bos    — king's BOS sensitivity baseline
  delta_student    — student_with_bos - student_no_bos
  delta_king       — king_with_bos - king_no_bos
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import os
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("bos-probe")

BOS_ID = 2
SEQ_LEN = 2048
DEFAULT_N = 500


def compute_losses_both(model, seqs: "torch.Tensor", device: str, bs: int) -> tuple[float, float]:
    """Run the model twice on each batch — once with BOS prepend, once without.
    Returns (mean_no_bos, mean_with_bos). Uses eval_torch-style loss
    formula (mean per-token CE over 2047 positions, averaged across seqs)."""
    import torch
    import torch.nn.functional as F

    n = seqs.size(0)
    losses_no_bos = []
    losses_with_bos = []
    for i in range(0, n, bs):
        raw = seqs[i:i + bs].to(device, non_blocking=True)
        # --- no BOS (validator methodology) ---
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=raw).logits
        shift_logits = logits[:, :-1, :].float()
        shift_labels = raw[:, 1:]
        V = shift_logits.size(-1)
        per_tok = F.cross_entropy(
            shift_logits.reshape(-1, V),
            shift_labels.reshape(-1),
            reduction="none",
        ).view(shift_labels.shape)
        losses_no_bos.append(per_tok.mean(dim=1).cpu())

        # --- with BOS prepend ---
        bos = torch.full((raw.size(0), 1), BOS_ID, dtype=raw.dtype, device=device)
        input_ids = torch.cat([bos, raw[:, :-1]], dim=1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=input_ids).logits
        shift_logits = logits[:, :-1, :].float()
        shift_labels = raw[:, :-1]
        per_tok = F.cross_entropy(
            shift_logits.reshape(-1, V),
            shift_labels.reshape(-1),
            reduction="none",
        ).view(shift_labels.shape)
        losses_with_bos.append(per_tok.mean(dim=1).cpu())

    import torch as T
    return (float(T.cat(losses_no_bos).mean().item()),
            float(T.cat(losses_with_bos).mean().item()))


def main():
    import numpy as np
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    ap = argparse.ArgumentParser()
    ap.add_argument("--student-path", required=True,
                    help="Path to student .safetensors submission file "
                         "OR a local HF-layout directory (config+model)")
    ap.add_argument("--king-path", required=True,
                    help="Local HF-layout directory for king (e.g. king_candidates/<sha>)")
    ap.add_argument("--shard-id", type=int, default=399,
                    help="Shard ID to sample from (0-1991)")
    ap.add_argument("--n", type=int, default=DEFAULT_N,
                    help="Number of sequences to sample (default 500)")
    ap.add_argument("--bs", type=int, default=4,
                    help="Forward batch size")
    ap.add_argument("--seed", type=str, default="bos-delta:v1",
                    help="Seed string for PCG64 (matches validator's format)")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    # --- sample sequences via validator's algorithm ---
    shard_path = f"/root/teutonic/shards/shard_cache/shard_{args.shard_id:06d}.npy"
    if not os.path.exists(shard_path):
        log.error("shard not in cache at %s; download or pick another shard_id", shard_path)
        return 1
    arr = np.load(shard_path, mmap_mode="r")
    n_seqs = len(arr) // SEQ_LEN
    log.info("shard %d: %d total sequences", args.shard_id, n_seqs)

    seed = int.from_bytes(
        hashlib.blake2b(args.seed.encode(), digest_size=8).digest(), "little"
    )
    rng = np.random.Generator(np.random.PCG64(seed))
    n_sample = min(args.n, n_seqs)
    indices = rng.choice(n_seqs, size=n_sample, replace=False).tolist()

    idx_arr = np.empty((n_sample, SEQ_LEN), dtype=np.int64)
    for row, idx in enumerate(indices):
        start = idx * SEQ_LEN
        idx_arr[row] = arr[start:start + SEQ_LEN]
    seqs = torch.from_numpy(idx_arr).contiguous()
    log.info("sampled %d sequences with seed=%s", n_sample, args.seed)

    torch.cuda.set_device(args.device)

    # --- KING measurement ---
    log.info("loading king from %s ...", args.king_path)
    t0 = time.time()
    king = AutoModelForCausalLM.from_pretrained(
        args.king_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(args.device).eval()
    log.info("king loaded in %.1fs, VRAM=%.2f GB",
             time.time() - t0, torch.cuda.memory_allocated(args.device) / 1e9)

    t0 = time.time()
    king_no_bos, king_with_bos = compute_losses_both(king, seqs, args.device, args.bs)
    log.info("king losses computed in %.1fs", time.time() - t0)
    log.info("  king_no_bos   = %.4f", king_no_bos)
    log.info("  king_with_bos = %.4f", king_with_bos)
    log.info("  king delta    = %+.4f", king_with_bos - king_no_bos)

    del king
    torch.cuda.empty_cache()

    # --- STUDENT measurement ---
    log.info("loading student from %s ...", args.student_path)
    t0 = time.time()
    student_path = args.student_path
    if student_path.endswith(".safetensors"):
        # Build a staging dir from the king (for config+tokenizer) + our safetensors
        import shutil, tempfile
        stage = Path(tempfile.mkdtemp(prefix="student_stage_"))
        for p in Path(args.king_path).iterdir():
            if p.suffix in (".json",) or "tokenizer" in p.name:
                shutil.copy2(p, stage / p.name)
        shutil.copy2(student_path, stage / "model.safetensors")
        student_path = str(stage)
        log.info("staged student into %s", student_path)
    student = AutoModelForCausalLM.from_pretrained(
        student_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(args.device).eval()
    log.info("student loaded in %.1fs, VRAM=%.2f GB",
             time.time() - t0, torch.cuda.memory_allocated(args.device) / 1e9)

    t0 = time.time()
    student_no_bos, student_with_bos = compute_losses_both(student, seqs, args.device, args.bs)
    log.info("student losses computed in %.1fs", time.time() - t0)
    log.info("  student_no_bos   = %.4f  (validator-comparable)", student_no_bos)
    log.info("  student_with_bos = %.4f  (training-comparable)", student_with_bos)
    delta_student = student_with_bos - student_no_bos
    log.info("  student delta    = %+.4f", delta_student)

    # --- Verdict ---
    log.info("=" * 60)
    log.info("SUMMARY")
    log.info("  king_no_bos:    %.4f  (expect ~2.85 vs validator)", king_no_bos)
    log.info("  king_with_bos:  %.4f", king_with_bos)
    log.info("  king delta:     %+.4f", king_with_bos - king_no_bos)
    log.info("")
    log.info("  student_no_bos:   %.4f  ← SUBMIT-AGAINST VALIDATOR number", student_no_bos)
    log.info("  student_with_bos: %.4f  ← training-tracked number", student_with_bos)
    log.info("  student delta:    %+.4f", delta_student)
    log.info("")
    log.info("  gap to king (no-BOS): %+.4f  (positive = we're better)",
             king_no_bos - student_no_bos)
    log.info("")
    if abs(delta_student) < 0.03:
        log.info("VERDICT: delta < 0.03 → training-to-eval mismatch NEGLIGIBLE")
    elif abs(delta_student) < 0.08:
        log.info("VERDICT: delta in [0.03, 0.08] → moderate inflation; factor into margin")
    else:
        log.info("VERDICT: delta > 0.08 → LARGE mismatch; consider retraining without BOS")
    log.info("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
