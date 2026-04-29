"""
Teutonic SN3 — LR Sweep on 8x B200 with FSDP.

Sequential 5 x 1B-token configs, all reading the same 3 sweep shards in the same
order, with identical batch size to the main run (32 seqs/GPU x 2 accum x 8 GPUs
= 1M tokens/step).

Base model: unconst/Teutonic-I (reloaded fresh for each LR).
Schedule: 100 warmup + 853 stable @ target_lr = 953 steps / ~1B tokens.
Ranking: mean of last 100 step losses.

Launch:
    cd ~/teutonic
    source .venv/bin/activate
    torchrun --standalone --nproc_per_node=8 sweep.py \\
        --shards-dir ~/teutonic/shards/sweep \\
        --out-dir ~/teutonic/run_state/sweep_out \\
        --lrs 1e-4 2e-4 3e-4 5e-4 8e-4
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import re
import signal
import sys
import time
from collections import deque
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from transformers import AutoConfig, AutoModelForCausalLM


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

BASE_MODEL = "unconst/Teutonic-I"
SEQ_LEN = 2048
PER_GPU_BATCH = 16
GRAD_ACCUM = 4
WARMUP_STEPS = 100
STABLE_STEPS = 853
TOTAL_STEPS = WARMUP_STEPS + STABLE_STEPS  # 953
LOSS_WINDOW = 100
GRAD_CLIP = 1.0
ADAM_BETAS = (0.9, 0.95)
ADAM_EPS = 1e-8
WEIGHT_DECAY = 0.1

# Instability thresholds
REGRESSION_THRESHOLD = 0.5   # single-step jump after warmup
GRAD_NORM_SPIKE_MULT = 10.0  # sustained multiple of baseline
GRAD_NORM_SPIKE_WINDOW = 20  # steps sustained to reject


# ---------------------------------------------------------------------------
# Distributed setup
# ---------------------------------------------------------------------------

def setup_dist() -> tuple[int, int, int]:
    """Initialize process group. Returns (rank, local_rank, world_size)."""
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", init_method="env://")
    return rank, local_rank, world_size


def cleanup_dist() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def rank0(msg: str, rank: int) -> None:
    if rank == 0:
        print(msg, flush=True)


# ---------------------------------------------------------------------------
# Shard loading (deterministic, identical across configs)
# ---------------------------------------------------------------------------

SHARD_FILE_RE = re.compile(r"shard_(\d+)\.npy$")


def discover_sweep_shards(shards_dir: Path) -> List[tuple[int, Path]]:
    """Return [(shard_id, path), ...] sorted by shard_id."""
    out: List[tuple[int, Path]] = []
    for p in sorted(shards_dir.glob("shard_*.npy")):
        m = SHARD_FILE_RE.search(p.name)
        if m:
            out.append((int(m.group(1)), p))
    if not out:
        raise FileNotFoundError(f"No shard_*.npy files found in {shards_dir}")
    return out


def get_seq_perm(shard_id: int, visit_number: int, n_seqs: int) -> np.ndarray:
    """Deterministic per (shard_id, visit_number) — same function as main run."""
    seed = hash((shard_id, visit_number)) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    return rng.permutation(n_seqs)


class SweepDataStream:
    """
    Yields (rank, local_step) -> 1D token tensor of length SEQ_LEN * PER_GPU_BATCH.

    All ranks and all configs see identical data ordering. Rank k on step s
    takes the slice [s*world_size + k] of the global sequence stream.

    Each config starts from shard 0, sequence 0, visit_number 0.
    """

    def __init__(self, shards: List[tuple[int, Path]], world_size: int, rank: int):
        self.shards = shards
        self.world_size = world_size
        self.rank = rank
        self.seq_len = SEQ_LEN
        self.per_gpu_batch = PER_GPU_BATCH
        # Global sequences per step (summed over ranks)
        self.global_seqs_per_step = PER_GPU_BATCH * world_size

        self._shard_idx = 0
        self._seqs_consumed_in_shard = 0
        self._current_shard_arr: Optional[np.ndarray] = None
        self._current_seq_perm: Optional[np.ndarray] = None
        self._load_current_shard()

    def _load_current_shard(self) -> None:
        shard_id, path = self.shards[self._shard_idx]
        arr = np.load(path, mmap_mode="r")
        # Truncate to a whole number of sequences
        n_seqs = arr.shape[0] // self.seq_len
        arr = arr[: n_seqs * self.seq_len].reshape(n_seqs, self.seq_len)
        self._current_shard_arr = arr
        self._current_seq_perm = get_seq_perm(shard_id, visit_number=0, n_seqs=n_seqs)
        self._seqs_consumed_in_shard = 0

    def reset(self) -> None:
        self._shard_idx = 0
        self._load_current_shard()

    def _advance_shard(self) -> None:
        self._shard_idx += 1
        if self._shard_idx >= len(self.shards):
            raise RuntimeError(
                f"Sweep ran out of data at shard {self._shard_idx}. "
                f"Need more shards or fewer steps."
            )
        self._load_current_shard()

    def next_batch(self) -> torch.Tensor:
        """
        Return a [PER_GPU_BATCH, SEQ_LEN] int64 tensor for this rank for the
        next global step.
        """
        arr = self._current_shard_arr
        perm = self._current_seq_perm
        n_seqs = arr.shape[0]

        # Sequences needed globally this step
        needed_global = self.global_seqs_per_step
        # If current shard doesn't have enough remaining sequences for a whole
        # global step, roll over to next shard cleanly.
        if self._seqs_consumed_in_shard + needed_global > n_seqs:
            self._advance_shard()
            arr = self._current_shard_arr
            perm = self._current_seq_perm
            n_seqs = arr.shape[0]

        start_global = self._seqs_consumed_in_shard
        # This rank's slice of the global step
        my_start = start_global + self.rank * PER_GPU_BATCH
        my_end = my_start + PER_GPU_BATCH
        my_perm_indices = perm[my_start:my_end]
        # Gather the actual sequence rows (numpy fancy indexing -> copy)
        batch_np = np.asarray(arr[my_perm_indices], dtype=np.int64)
        self._seqs_consumed_in_shard += needed_global
        return torch.from_numpy(batch_np)


# ---------------------------------------------------------------------------
# Model + FSDP
# ---------------------------------------------------------------------------

def build_model(local_rank: int, rank: int) -> FSDP:
    """Fresh load of unconst/Teutonic-I wrapped in FSDP."""
    rank0(f"[build_model] loading {BASE_MODEL} ...", rank)
    config = AutoConfig.from_pretrained(BASE_MODEL)
    # Force SDPA (FA2 + Gemma3 training = broken per gotcha #1)
    config._attn_implementation = "sdpa"
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        config=config,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    # HF sets use_cache=True by default; incompatible with grad ckpt
    if hasattr(model, "config"):
        model.config.use_cache = False

    # Find the decoder-layer class for wrap policy
    decoder_layer_cls = None
    for module in model.modules():
        cls_name = module.__class__.__name__
        if "DecoderLayer" in cls_name:
            decoder_layer_cls = module.__class__
            break
    if decoder_layer_cls is None:
        raise RuntimeError("Could not find DecoderLayer class in model")
    rank0(f"[build_model] wrap policy on {decoder_layer_cls.__name__}", rank)

    # Apply activation checkpointing to each decoder layer BEFORE FSDP wrap.
    # FSDP + HF gradient_checkpointing_enable() is flaky with use_orig_params=True;
    # applying checkpoint_wrapper directly is the reliable path.
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        apply_activation_checkpointing,
        checkpoint_wrapper,
        CheckpointImpl,
    )
    non_reentrant_wrapper = functools.partial(
        checkpoint_wrapper,
        checkpoint_impl=CheckpointImpl.NO_REENTRANT,
    )
    apply_activation_checkpointing(
        model,
        checkpoint_wrapper_fn=non_reentrant_wrapper,
        check_fn=lambda m: isinstance(m, decoder_layer_cls),
    )
    rank0(f"[build_model] activation checkpointing applied to decoder layers", rank)

    wrap_policy = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={decoder_layer_cls},
    )

    mp_policy = MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,  # grad reduction in fp32 (stability)
        buffer_dtype=torch.bfloat16,
    )

    fsdp_model = FSDP(
        model,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        auto_wrap_policy=wrap_policy,
        mixed_precision=mp_policy,
        device_id=torch.cuda.current_device(),
        use_orig_params=True,
        sync_module_states=True,
    )
    return fsdp_model


def build_optimizer(model: FSDP, lr: float) -> torch.optim.AdamW:
    # Gotcha #2: fused=False (bf16 + tied embeddings).
    return torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=ADAM_BETAS,
        eps=ADAM_EPS,
        weight_decay=WEIGHT_DECAY,
        fused=False,
    )


def lr_at_step(step: int, target_lr: float) -> float:
    """Linear warmup 0 -> target_lr over WARMUP_STEPS, then flat."""
    if step < WARMUP_STEPS:
        return target_lr * (step + 1) / WARMUP_STEPS
    return target_lr


def set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


# ---------------------------------------------------------------------------
# One sweep config
# ---------------------------------------------------------------------------

def run_one_config(
    lr: float,
    data_stream: SweepDataStream,
    rank: int,
    local_rank: int,
    world_size: int,
    out_dir: Path,
) -> Dict:
    """Run a single LR config for TOTAL_STEPS and return result dict."""
    rank0(f"\n{'='*60}\n[config] LR = {lr:.2e}\n{'='*60}", rank)
    # Fresh data stream ordering (same shards, from sequence 0)
    data_stream.reset()

    model = build_model(local_rank, rank)
    optimizer = build_optimizer(model, lr)

    loss_window: deque = deque(maxlen=LOSS_WINDOW)
    grad_norm_history: deque = deque(maxlen=50)  # for baseline
    per_step_log: List[Dict] = []

    status = "OK"
    abort_reason = None

    step_start_time = time.time()
    t0 = time.time()

    for step in range(TOTAL_STEPS):
        # Set LR (linear warmup → flat)
        cur_lr = lr_at_step(step, lr)
        set_lr(optimizer, cur_lr)

        optimizer.zero_grad(set_to_none=True)

        step_loss_accum = 0.0
        # Gradient accumulation
        for accum_i in range(GRAD_ACCUM):
            batch = data_stream.next_batch().to(
                local_rank, non_blocking=True
            )  # [B, T]
            input_ids = batch
            labels = batch.clone()

            # All-but-last-token prediction: shift inside HF
            out = model(input_ids=input_ids, labels=labels)
            loss = out.loss / GRAD_ACCUM
            loss.backward()
            step_loss_accum += loss.detach().float().item() * GRAD_ACCUM

        # Average loss over accum micro-steps
        step_loss_local = step_loss_accum / GRAD_ACCUM

        # All-reduce loss across ranks (report global mean)
        loss_tensor = torch.tensor(step_loss_local, device=local_rank)
        dist.all_reduce(loss_tensor, op=dist.ReduceOp.AVG)
        global_loss = loss_tensor.item()

        # Gradient clipping (FSDP supports this on the wrapped model)
        grad_norm = model.clip_grad_norm_(GRAD_CLIP).item()

        # Instability checks
        if not math.isfinite(global_loss):
            status = "UNSTABLE"
            abort_reason = f"non-finite loss at step {step}: {global_loss}"
            rank0(f"[ABORT] {abort_reason}", rank)
            break
        if not math.isfinite(grad_norm):
            status = "UNSTABLE"
            abort_reason = f"non-finite grad norm at step {step}: {grad_norm}"
            rank0(f"[ABORT] {abort_reason}", rank)
            break

        optimizer.step()

        loss_window.append(global_loss)
        grad_norm_history.append(grad_norm)

        # After warmup: check single-step regression
        if step > WARMUP_STEPS and len(loss_window) >= 10:
            recent_min = min(list(loss_window)[-10:-1])
            if global_loss - recent_min > REGRESSION_THRESHOLD:
                status = "UNSTABLE"
                abort_reason = (
                    f"loss regression at step {step}: {global_loss:.4f} vs recent "
                    f"min {recent_min:.4f}"
                )
                rank0(f"[ABORT] {abort_reason}", rank)
                break

        # Grad norm spike check (sustained)
        if step > WARMUP_STEPS + GRAD_NORM_SPIKE_WINDOW:
            baseline = np.median(list(grad_norm_history)[:-GRAD_NORM_SPIKE_WINDOW])
            recent = list(grad_norm_history)[-GRAD_NORM_SPIKE_WINDOW:]
            if baseline > 0 and all(g > GRAD_NORM_SPIKE_MULT * baseline for g in recent):
                status = "UNSTABLE"
                abort_reason = (
                    f"sustained grad norm spike at step {step}: "
                    f"baseline={baseline:.3f}, recent avg={np.mean(recent):.3f}"
                )
                rank0(f"[ABORT] {abort_reason}", rank)
                break

        # Log on rank 0
        if rank == 0 and (step < 10 or step % 25 == 0 or step == TOTAL_STEPS - 1):
            now = time.time()
            dt = now - step_start_time
            step_start_time = now
            tokens_per_step = PER_GPU_BATCH * GRAD_ACCUM * world_size * SEQ_LEN
            tok_s = tokens_per_step / max(dt, 1e-9)
            rolling_mean = float(np.mean(loss_window)) if loss_window else float("nan")
            print(
                f"[lr={lr:.2e}] step {step:4d}/{TOTAL_STEPS} "
                f"loss={global_loss:.4f} roll100={rolling_mean:.4f} "
                f"gn={grad_norm:.3f} lr={cur_lr:.2e} tok/s={tok_s:,.0f}",
                flush=True,
            )
            per_step_log.append({
                "step": step,
                "loss": global_loss,
                "rolling_mean_100": rolling_mean,
                "grad_norm": grad_norm,
                "lr": cur_lr,
            })

    # Final result
    if status == "OK":
        final_loss = float(np.mean(loss_window))
        rank0(f"[config done] LR={lr:.2e} final_loss(last{LOSS_WINDOW})={final_loss:.4f} "
              f"wall={time.time()-t0:.1f}s", rank)
    else:
        final_loss = None
        rank0(f"[config done] LR={lr:.2e} UNSTABLE ({abort_reason})", rank)

    result = {
        "lr": lr,
        "status": status,
        "final_loss": final_loss,
        "abort_reason": abort_reason,
        "steps_completed": len(loss_window) if status == "OK" else (step if status != "OK" else 0),
        "wall_seconds": time.time() - t0,
        "per_step_log_sample": per_step_log,
    }

    # Rank 0 writes per-config result incrementally
    if rank == 0:
        cfg_path = out_dir / f"result_lr_{lr:.0e}.json"
        with open(cfg_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"[saved] {cfg_path}", flush=True)

    # Free memory before next config
    del optimizer
    del model
    torch.cuda.empty_cache()
    dist.barrier()
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--lrs",
        type=float,
        nargs="+",
        default=[1e-4, 2e-4, 3e-4, 5e-4, 8e-4],
    )
    args = parser.parse_args()

    rank, local_rank, world_size = setup_dist()
    try:
        args.out_dir.mkdir(parents=True, exist_ok=True)

        # Discover shards
        shards = discover_sweep_shards(args.shards_dir)
        if rank == 0:
            print(f"[sweep] shards: {[(sid, p.name) for sid, p in shards]}", flush=True)
            # Record which shards were used (for main-run disjointness)
            with open(args.out_dir / "sweep_shards.json", "w") as f:
                json.dump(
                    {"shard_ids": [sid for sid, _ in shards],
                     "files": [str(p) for _, p in shards]},
                    f, indent=2,
                )
            print(f"[sweep] world_size={world_size} per_gpu_batch={PER_GPU_BATCH} "
                  f"grad_accum={GRAD_ACCUM} -> {PER_GPU_BATCH*GRAD_ACCUM*world_size*SEQ_LEN:,} "
                  f"tokens/step", flush=True)
            print(f"[sweep] LRs: {args.lrs}", flush=True)

        dist.barrier()

        data_stream = SweepDataStream(shards, world_size=world_size, rank=rank)

        all_results: List[Dict] = []
        for lr in args.lrs:
            result = run_one_config(
                lr=lr,
                data_stream=data_stream,
                rank=rank,
                local_rank=local_rank,
                world_size=world_size,
                out_dir=args.out_dir,
            )
            all_results.append(result)

        # Summary on rank 0
        if rank == 0:
            summary_path = args.out_dir / "sweep_summary.json"
            ok_results = [r for r in all_results if r["status"] == "OK"]
            winner = None
            if ok_results:
                winner = min(ok_results, key=lambda r: r["final_loss"])
            summary = {
                "results": all_results,
                "winner_lr": winner["lr"] if winner else None,
                "winner_final_loss": winner["final_loss"] if winner else None,
            }
            with open(summary_path, "w") as f:
                json.dump(summary, f, indent=2)

            print("\n" + "=" * 60, flush=True)
            print("SWEEP SUMMARY", flush=True)
            print("=" * 60, flush=True)
            for r in all_results:
                if r["status"] == "OK":
                    print(f"  LR={r['lr']:.2e}  final_loss={r['final_loss']:.4f}  "
                          f"wall={r['wall_seconds']:.0f}s", flush=True)
                else:
                    print(f"  LR={r['lr']:.2e}  UNSTABLE  ({r['abort_reason']})", flush=True)
            print("=" * 60, flush=True)
            if winner:
                print(f"WINNER: LR={winner['lr']:.2e}  "
                      f"final_loss={winner['final_loss']:.4f}", flush=True)
            else:
                print("NO STABLE CONFIGS — investigate before main run", flush=True)
            print(f"[saved] {summary_path}", flush=True)

    finally:
        cleanup_dist()


if __name__ == "__main__":
    main()
