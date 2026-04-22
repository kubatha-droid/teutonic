"""
Production training entry point for Teutonic Subnet 3 (Teutonic-III).

Pipeline:
  Playlist (seed=42, target=150B tokens, excluded eval shards)
  -> InterleavedShardLoader (4 concurrent shards, rank-aware stride)
  -> Gemma4ForCausalLM ~3.3B (seed: unconst/Teutonic-III, sdpa + bf16)
  -> DDP
  -> AdamW(betas=0.9/0.95, wd=0.1) with cosine(peak=6e-5, min=6e-6, warmup=1500)
  -> submission checkpoint every 3B tokens (full checkpoint same cadence,
     rolling-3 retention for full / permanent retention for submissions)
  -> local probe_check gate on every submission

Launch:
  # 2x B200 preflight smoke (Phase 1, ~250M tokens)
  torchrun --nproc_per_node=2 train_v1.py --phase fresh \\
      --out-dir ~/teutonic/smoke_2xb200 \\
      --total-steps 3800 --warmup-steps 150 --stop-at-step 1900 \\
      --micro-batch 8 --grad-accum 4 \\
      --peak-lr 6e-5 --min-lr 6e-6 \\
      --checkpoint-every 1000 --submission-every 1000

  # Resume after preemption
  torchrun --nproc_per_node=2 train_v1.py --phase resume \\
      --out-dir ~/teutonic/smoke_2xb200

  # Production fresh run (8x B200) — adapt --nproc_per_node and horizon
  torchrun --nproc_per_node=8 train_v1.py \\
      --phase fresh --out-dir ~/teutonic/main_run_v1

  # CPU sanity (single-process, no torchrun)
  python train_v1.py --phase fresh --device cpu \\
      --out-dir /tmp/sanity --total-steps 10 --micro-batch 2 --grad-accum 1 \\
      --warmup-steps 2 --ckpt-every 5 --attn-impl sdpa

Defaults (Teutonic-III era):
- king_dir:     unconst/Teutonic-III
- attn_impl:    sdpa (eval-server's known-good path for Gemma4)
- Liger:        OFF (Gemma4 kernels unverified)
- torch.compile: OFF (enable via --use-compile after the smoke)

Design invariants:
- Wrap order is Liger -> DDP -> torch.compile (checkpoint.unwrap_model
  asserts this)
- RNG is gathered across ranks at every full checkpoint and restored
  per-rank on resume
- Loss is all-reduced for logging consistency
- Atomic checkpoint writes via .tmp + rename; latest.json written LAST
- Every submission is probed locally; verdict recorded in submission_metadata.json
- Architecture (vocab/hidden/layers/heads/model_type/architectures) is
  asserted against Teutonic-III canonical values before training starts
"""

# Must be set before any torch import for compile to pick it up.
import os
os.environ.setdefault("TORCHDYNAMO_CAPTURE_SCALAR_OUTPUTS", "1")

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoConfig, AutoModelForCausalLM

from shard_loader import (
    FORBIDDEN_TRAINING_TOKEN_IDS,
    InterleavedShardLoader,
    ShardPlaylist,
    fetch_manifest,
)
from checkpoint import (
    cleanup_old_full_checkpoints,
    cleanup_old_submissions,
    load_latest_checkpoint,
    save_checkpoint,
    save_submission_checkpoint,
)

torch._dynamo.config.capture_scalar_outputs = True


# ==========================================================================
# Production defaults (CLI-overridable)
# ==========================================================================

DEFAULTS = {
    # training horizon
    "train_steps": 150_000,
    "warmup_steps": 1_500,
    # Teutonic-III proposed main-run LR (revised down from Teutonic-I's 1e-4).
    # Any LR-related bug should therefore surface in the 2xB200 smoke that
    # uses the same peak value.
    "peak_lr": 6e-5,
    "min_lr": 6e-6,
    "micro_batch": 32,
    "accum": 2,
    "seq_len": 2048,
    # checkpointing
    "full_ckpt_every_steps": 3_000,
    "submission_ckpt_every_steps": 3_000,
    "full_ckpt_every_tokens": 0,        # 0 = use step-based cadence
    "submission_ckpt_every_tokens": 0,  # 0 = use step-based cadence
    "keep_last_n_full": 3,
    # data
    "n_concurrent_shards": 4,
    "prefetch_ahead": 3,
    "cache_retain": 2,
    "seed": 42,
    "n_spare_shards": 9,
    "playlist_tokens": 150_000_000_000,
    # total_tokens sizes the cosine LR schedule. Decoupled from
    # playlist_tokens because the schedule horizon can legitimately differ
    # from the amount of data enumerated (e.g., 150B-shaped schedule but the
    # run stops at 50B — see --stop-at-tokens).
    "total_tokens": 150_000_000_000,
    "stop_at_tokens": 0,
    "keep_last_n_submissions": 10,
    # model — Teutonic-III seed king (HF repo id or local path both accepted
    # by AutoModelForCausalLM.from_pretrained).
    "king_dir": "unconst/Teutonic-III",
    # paths
    "shard_cache_dir": "~/teutonic/shard_cache",
    "eval_shards_config": "~/teutonic/eval_shards.json",
    # logging
    "log_every": 10,
}


# ==========================================================================
# Distributed setup / build helpers
# ==========================================================================

def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )


# Teutonic-III architecture invariants — these values must match the
# validator's config check. Mismatch means you've loaded the wrong model
# or the upstream config drifted; halt training.
TEUTONIC_III_CONFIG = {
    "vocab_size": 262144,
    "hidden_size": 2304,
    "num_hidden_layers": 18,
    "num_attention_heads": 8,
    "num_key_value_heads": 4,
    "head_dim": 256,
    "intermediate_size": 9216,
    "model_type": "gemma4_text",
}
TEUTONIC_III_ARCHITECTURES = ["Gemma4ForCausalLM"]


def assert_teutonic_iii_config(cfg, rank: int) -> None:
    """Halt if the loaded config isn't Teutonic-III. The validator rejects
    submissions whose `vocab_size/hidden_size/num_hidden_layers/
    num_attention_heads/num_key_value_heads/head_dim/intermediate_size/
    model_type` don't match the king's, and requires
    `architectures == ['Gemma4ForCausalLM']`."""
    mismatches = []
    for key, expected in TEUTONIC_III_CONFIG.items():
        actual = getattr(cfg, key, None)
        if actual != expected:
            mismatches.append(f"{key}: expected {expected}, got {actual}")
    actual_arch = getattr(cfg, "architectures", None)
    if actual_arch != TEUTONIC_III_ARCHITECTURES:
        mismatches.append(
            f"architectures: expected {TEUTONIC_III_ARCHITECTURES}, got {actual_arch}"
        )
    if mismatches:
        raise RuntimeError(
            "Teutonic-III config mismatch:\n  " + "\n  ".join(mismatches)
            + "\nAborting — training on a non-conforming architecture would "
            "produce submissions the validator silently rejects."
        )
    log(rank, "architecture: Teutonic-III config asserted OK")


def setup_distributed(device_kind: str):
    """Return (rank, world_size, local_rank, torch.device).

    device_kind: "cuda" for production (DDP/nccl from torchrun env);
                 "cpu" for single-process sanity (no dist)."""
    if device_kind == "cpu":
        return 0, 1, 0, torch.device("cpu")
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank, torch.device(f"cuda:{local_rank}")


def log(rank: int, msg: str) -> None:
    if rank == 0:
        print(msg, flush=True)


def build_model(args, rank: int, local_rank: int, device: torch.device):
    """Load model, apply Liger (CUDA), wrap in DDP, then compile.

    Wrap order — Liger (in place) -> DDP -> compile — is what
    checkpoint.unwrap_model expects. Do not reorder."""
    is_cuda = device.type == "cuda"

    if args.use_liger and is_cuda:
        # Liger support for Gemma4 is uncertain at the time of writing.
        # Default is OFF; enabling is explicit opt-in via --use-liger.
        from liger_kernel.transformers import apply_liger_kernel_to_gemma3_text
        apply_liger_kernel_to_gemma3_text(
            rope=True, rms_norm=True, geglu=True,
            cross_entropy=False,
            fused_linear_cross_entropy=True,
        )
        log(rank, "Applied Liger patches (NOTE: Gemma4 support unverified)")
    elif args.use_liger and not is_cuda:
        log(rank, "Liger skipped (CPU mode)")

    cfg = AutoConfig.from_pretrained(os.path.expanduser(args.king_dir))
    cfg.use_cache = False
    assert_teutonic_iii_config(cfg, rank)

    dtype = torch.bfloat16 if is_cuda else torch.float32
    attn_impl = args.attn_impl
    if not is_cuda and attn_impl == "flash_attention_2":
        attn_impl = "eager"
        log(rank, "Forcing attn_impl=eager on CPU (FA2 unavailable)")

    model = AutoModelForCausalLM.from_pretrained(
        os.path.expanduser(args.king_dir),
        config=cfg,
        torch_dtype=dtype,
        attn_implementation=attn_impl,
    ).to(device)
    model.train()

    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    # DDP wrap (CUDA only, and only in a distributed launch).
    if is_cuda and dist.is_available() and dist.is_initialized():
        model = DDP(model, device_ids=[local_rank], gradient_as_bucket_view=True)
        log(rank, f"wrapped in DDP on local_rank={local_rank}")

    # Compile AFTER DDP.
    if args.use_compile and is_cuda:
        log(rank, "applying torch.compile (first fwd+bwd ~60-90s)")
        model = torch.compile(model, mode="default", dynamic=False)
    elif args.use_compile and not is_cuda:
        log(rank, "torch.compile skipped (CPU mode)")

    return model


# ==========================================================================
# LR schedule — cosine with linear warmup, floor at min_lr
# ==========================================================================

def cadence_fires(tokens_consumed: int, prev_tokens_consumed: int,
                  tokens_cadence: int, step: int, step_cadence: int) -> bool:
    """Return True iff a periodic save should fire this optimizer step.

    Token cadence wins when set (>0): fires iff tokens_consumed crosses a
    multiple of tokens_cadence during this step — i.e.,
    `tokens_consumed // tc` differs from `prev_tokens_consumed // tc`.
    The crossing detection is robust to arbitrary step sizes; it fires
    exactly once per bucket regardless of world_size or micro_batch.

    Step cadence fallback (tokens_cadence == 0): fires at
    `step % step_cadence == 0`, the legacy behavior.

    Pure function, no side effects."""
    if tokens_cadence > 0:
        return (tokens_consumed // tokens_cadence
                > prev_tokens_consumed // tokens_cadence)
    return step % step_cadence == 0


def lr_at_tokens(tokens_consumed: int, peak_lr: float, min_lr: float,
                 warmup_tokens: int, total_tokens: int) -> float:
    """Cosine LR with linear warmup, driven by cumulative token count.

    Decoupling LR from step count means the curve is invariant across
    world-size changes: a 2x→8x resume lands on the same LR at the same
    cumulative tokens, not a shifted one because step granularity changed.

    Warmup region: tokens_consumed in [0, warmup_tokens). Cosine region:
    tokens_consumed in [warmup_tokens, total_tokens]. Past total_tokens
    the schedule clamps to min_lr (cosine is at its trough)."""
    if tokens_consumed < warmup_tokens:
        return peak_lr * tokens_consumed / max(1, warmup_tokens)
    progress = (tokens_consumed - warmup_tokens) / max(1, total_tokens - warmup_tokens)
    progress = min(progress, 1.0)
    cos = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (peak_lr - min_lr) * cos


# ==========================================================================
# Playlist loading / generation
# ==========================================================================

def load_or_create_playlist(args, rank: int, world_size: int) -> ShardPlaylist:
    out_dir = Path(args.out_dir)
    playlist_path = Path(args.playlist_path) if args.playlist_path else out_dir / "shard_order.json"

    if playlist_path.exists():
        log(rank, f"loading existing playlist from {playlist_path}")
        return ShardPlaylist.load(str(playlist_path))

    log(rank, f"no playlist at {playlist_path}; generating (seed={args.seed})")
    if rank == 0:
        manifest = fetch_manifest()
        eval_cfg_path = os.path.expanduser(args.eval_shards_config)
        with open(eval_cfg_path) as f:
            eval_cfg = json.load(f)
        exclude = set(eval_cfg.get("eval_shard_ids", [])) | set(
            eval_cfg.get("diagnostic_shard_ids", [])
        )
        playlist_path.parent.mkdir(parents=True, exist_ok=True)
        ShardPlaylist.generate(
            manifest, exclude,
            target_tokens=args.playlist_tokens,
            n_spare_shards=args.n_spare_shards,
            seed=args.seed,
            output_path=str(playlist_path),
        )
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    return ShardPlaylist.load(str(playlist_path))


# ==========================================================================
# Forbidden-token safety check on first batch seen by this rank
# ==========================================================================

def assert_no_forbidden_tokens(ids: torch.Tensor, rank: int, device: torch.device) -> None:
    local_found = torch.zeros(1, dtype=torch.bool, device=device)
    flat = ids.flatten()
    for tok in FORBIDDEN_TRAINING_TOKEN_IDS:
        if (flat == tok).any():
            local_found[0] = True
            break
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(local_found, op=dist.ReduceOp.MAX)
    if bool(local_found.item()):
        raise RuntimeError(
            "FATAL: forbidden special-token IDs "
            f"{sorted(FORBIDDEN_TRAINING_TOKEN_IDS)} found in first training "
            "batch. The data pipeline may be inserting document separators "
            "that do not appear in the validator's evaluation distribution. "
            "Aborting before wasting compute on a distribution-mismatched run."
        )


# ==========================================================================
# Training
# ==========================================================================

def train(args):
    setup_logging()
    rank, world_size, local_rank, device = setup_distributed(args.device)
    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    log(rank, f"rank={rank}/{world_size} device={device} phase={args.phase}")

    # ---- Playlist ----------------------------------------------------
    playlist = load_or_create_playlist(args, rank, world_size)
    log(rank, f"playlist: {playlist.n_training_shards} training + "
               f"{playlist.n_spare_shards} spare; "
               f"actual_tokens={playlist.actual_tokens:,}")

    # ---- Manifest (for checksum verification in loader) --------------
    manifest = fetch_manifest()

    # ---- Data loader -------------------------------------------------
    loader = InterleavedShardLoader(
        playlist=playlist,
        cache_dir=os.path.expanduser(args.shard_cache_dir),
        manifest=manifest,
        seq_len=args.seq_len,
        n_concurrent_shards=args.n_concurrent_shards,
        prefetch_ahead=args.prefetch_ahead,
        cache_retain=args.cache_retain,
        rank=rank,
        world_size=world_size,
        start_prefetch=(device.type == "cuda"),
    )

    # ---- Model + optimizer -------------------------------------------
    model = build_model(args, rank, local_rank, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.peak_lr,
        betas=(0.9, 0.95),
        weight_decay=0.1,
        fused=False,
    )

    # ---- Resume ------------------------------------------------------
    # Returns (step, tokens_consumed). tokens_consumed is None for legacy
    # checkpoints saved before this field was added — in that case we
    # reconstruct from step × tokens_per_step and warn loudly, because the
    # reconstruction is only accurate if the resumed run uses the same
    # world_size/mb/ga/seq_len as the saving run.
    start_step, start_tokens, start_base_seed = load_latest_checkpoint(
        out_dir, model, optimizer, loader, rank, world_size, device,
        base_seed_fallback=args.seed,
    )
    # base_seed is persisted so future resumes can synthesize RNG for new
    # ranks on a world-size-up change. If legacy ckpt lacks it, fall back
    # to current CLI --seed (with a warn logged by load_latest_checkpoint).
    base_seed = start_base_seed if start_base_seed is not None else int(args.seed)

    # ---- Compile warmup (CUDA only, fresh runs) ----------------------
    if args.use_compile and device.type == "cuda" and start_step == 0:
        log(rank, "compile warmup (first pass ~60-90s)...")
        pre_warmup = loader.get_state()
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.accum):
            ids = loader.next_batch(args.micro_batch).to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(ids, labels=ids).loss / args.accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        loader.restore_state(pre_warmup)
        log(rank, "compile warmup done")

    # ---- Trajectory log path -----------------------------------------
    traj_path = out_dir / f"trajectory_{args.phase}.jsonl"
    if rank == 0 and args.phase == "fresh" and start_step == 0 and traj_path.exists():
        traj_path.unlink()

    # ---- Training loop -----------------------------------------------
    global_batch = args.micro_batch * args.accum * world_size
    log(rank, f"train_v1: phase={args.phase}, world_size={world_size}, "
               f"micro_batch={args.micro_batch}, grad_accum={args.accum}, "
               f"global_batch={global_batch}, peak_lr={args.peak_lr}, "
               f"total_steps={args.train_steps}, out_dir={args.out_dir}")
    log(rank, f"starting training from step {start_step} to {args.train_steps}")
    log(rank, f"{'step':<8}{'lr':<12}{'loss':<12}{'grad':<10}{'tok/s':<12}")

    step = start_step
    t_win = time.time()
    win_tokens = 0
    win_loss_sum = 0.0
    win_count = 0
    first_batch_checked = False

    global_tokens_per_step = args.micro_batch * args.accum * args.seq_len * world_size

    # Reconstruct tokens_consumed from legacy checkpoint if needed. Reconstruction
    # is exact only if the loading config matches the saving config (same
    # world_size/mb/ga/seq_len); warn loudly so a world-size-change resume is
    # caught rather than silently giving a wrong LR.
    if start_tokens is None:
        tokens_consumed = start_step * global_tokens_per_step
        if start_step > 0:
            log(rank, f"WARNING: legacy checkpoint lacks tokens_consumed; "
                      f"reconstructing from step ({start_step}) × "
                      f"tokens_per_step ({global_tokens_per_step:,}) = "
                      f"{tokens_consumed:,}. Resume onto a different "
                      f"world_size/mb/ga/seq_len than the one that wrote this "
                      f"checkpoint will produce an inaccurate LR.")
    else:
        tokens_consumed = int(start_tokens)
        log(rank, f"resumed at tokens_consumed={tokens_consumed:,} "
                  f"(total_tokens={args.total_tokens:,}, "
                  f"progress={tokens_consumed/args.total_tokens:.3%})")

    # Warmup in tokens. Prefer explicit --warmup-tokens (world-size-invariant);
    # fall back to legacy --warmup-steps × current global_tokens_per_step.
    # The derived form binds only the warmup region (first ~196M tokens at
    # 2xB200 / ~786M at 8xB200 for --warmup-steps 1500); any realistic
    # world-size-change resume happens well past warmup, so the cosine-region
    # LR curve is unaffected.
    if args.warmup_tokens is not None:
        warmup_tokens = int(args.warmup_tokens)
    else:
        warmup_tokens = args.warmup_steps * global_tokens_per_step

    def _save_full_ckpt(reason: str) -> None:
        log(rank, f"saving full checkpoint at step {step} "
                  f"(tokens={tokens_consumed:,}, reason={reason})")
        save_checkpoint(out_dir, step, model, optimizer,
                        scheduler_state=step, loader=loader,
                        tokens_consumed=tokens_consumed,
                        base_seed=base_seed,
                        rank=rank, world_size=world_size)
        cleanup_old_full_checkpoints(out_dir, keep=args.keep_last_n_full, rank=rank)

    def _save_sub_ckpt() -> None:
        save_submission_checkpoint(
            out_dir, step, model, rank,
            tokens_trained=tokens_consumed,
            probe_config_from=args.king_dir,
            probe_device=f"cuda:{local_rank}" if device.type == "cuda" else "cpu",
        )
        cleanup_old_submissions(
            out_dir, keep_rolling=args.keep_last_n_submissions, rank=rank,
        )

    while step < args.train_steps:
        step += 1
        # LR at this step = LR at the tokens consumed by the END of this step
        # (matching the original step-indexed behavior where step is 1-indexed
        # when evaluated).
        tokens_after_step = tokens_consumed + global_tokens_per_step
        lr = lr_at_tokens(tokens_after_step, args.peak_lr, args.min_lr,
                          warmup_tokens, args.total_tokens)
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss_sum = 0.0

        for _ in range(args.accum):
            ids = loader.next_batch(args.micro_batch).to(device, non_blocking=True)
            if not first_batch_checked:
                assert_no_forbidden_tokens(ids, rank, device)
                first_batch_checked = True
            if device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(ids, labels=ids).loss / args.accum
            else:
                loss = model(ids, labels=ids).loss / args.accum
            loss.backward()
            step_loss_sum += loss.item() * args.accum
            win_tokens += args.micro_batch * args.seq_len

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0
        ).item()
        optimizer.step()

        # Token counter advances only after optimizer.step() returns. A
        # microbatch that merely accumulated grads doesn't count; only a
        # completed optimizer update does.
        tokens_consumed += global_tokens_per_step

        step_loss = step_loss_sum / args.accum
        win_loss_sum += step_loss
        win_count += 1

        # All-reduce loss for logging consistency.
        if dist.is_available() and dist.is_initialized():
            loss_tensor = torch.tensor(step_loss, device=device)
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.AVG)
            step_loss_avg = loss_tensor.item()
        else:
            step_loss_avg = step_loss

        if rank == 0:
            with open(traj_path, "a") as f:
                f.write(json.dumps({
                    "step": step, "lr": lr,
                    "tokens": tokens_consumed,
                    "loss": step_loss_avg, "grad": grad_norm,
                }) + "\n")

        if step % args.log_every == 0 and rank == 0:
            dt = time.time() - t_win
            tps = (win_tokens * world_size) / dt if dt > 0 else 0.0
            mean_loss = win_loss_sum / max(1, win_count)
            print(
                f"{step:<8}{lr:<12.2e}{mean_loss:<12.4f}"
                f"{grad_norm:<10.2f}{tps:<12,.0f}",
                flush=True,
            )
            t_win = time.time()
            win_tokens = 0
            win_loss_sum = 0.0
            win_count = 0

        # Cadence decisions. Token-based flags (if >0) take precedence over
        # step-based; crossing a multiple of the token cadence during this
        # optimizer step fires the save. See cadence_fires() for details.
        prev_tokens = tokens_consumed - global_tokens_per_step
        fire_full_ckpt = cadence_fires(
            tokens_consumed, prev_tokens,
            args.full_ckpt_every_tokens, step, args.full_ckpt_every_steps,
        )
        fire_submission = cadence_fires(
            tokens_consumed, prev_tokens,
            args.submission_ckpt_every_tokens, step, args.submission_ckpt_every_steps,
        )

        # Full checkpoint (resume-shaped).
        if fire_full_ckpt:
            _save_full_ckpt(reason="cadence")

        # Submission checkpoint (bf16 weights only).
        if fire_submission:
            _save_sub_ckpt()

        if args.stop_at_step and step >= args.stop_at_step:
            log(rank, f"stop-at-step={args.stop_at_step} reached; exiting")
            break
        if args.stop_at_tokens and tokens_consumed >= args.stop_at_tokens:
            log(rank, f"stop-at-tokens={args.stop_at_tokens:,} reached "
                      f"(tokens_consumed={tokens_consumed:,}); exiting")
            break

    # Final checkpoints on exit. Each cadence handled independently so that
    # stopping at a step that happens to coincide with one cadence (say,
    # full) but not the other (submission) still produces both artifacts.
    # Uses the fire_* booleans from the last in-loop iteration so the logic
    # works identically for step-based and token-based cadences: if the
    # last iteration already fired a save, skip it here.
    if step > start_step:
        need_full = not fire_full_ckpt
        need_sub = not fire_submission
        if need_full:
            _save_full_ckpt(reason="final-on-exit")
        if need_sub:
            log(rank, f"saving final submission at exit step {step} "
                      f"(tokens={tokens_consumed:,})")
            _save_sub_ckpt()

    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    loader.close()


# ==========================================================================
# CLI
# ==========================================================================

def main():
    p = argparse.ArgumentParser()

    # Run mode
    p.add_argument("--phase", choices=["fresh", "resume"], required=True)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda",
                   help="cuda for production/torchrun; cpu for sanity test")
    p.add_argument("--out-dir", required=True)

    # Model / data
    p.add_argument("--king-dir", default=DEFAULTS["king_dir"])
    p.add_argument("--shard-cache-dir", default=DEFAULTS["shard_cache_dir"])
    p.add_argument("--eval-shards-config", default=DEFAULTS["eval_shards_config"])
    p.add_argument("--playlist-path", default=None,
                   help="Override playlist location. Default: {out_dir}/shard_order.json")

    # Horizon — accept both --train-steps (original) and --total-steps
    # (preflight doc) as aliases.
    p.add_argument("--train-steps", "--total-steps", type=int,
                   default=DEFAULTS["train_steps"])
    p.add_argument("--stop-at-step", type=int, default=0,
                   help="Early stop (for smoke-test phase 1). 0 = disabled")
    p.add_argument("--warmup-steps", type=int, default=DEFAULTS["warmup_steps"])
    # Token-based warmup: world-size-invariant. Takes precedence over
    # --warmup-steps when both are given. On a clean resume with a target
    # world_size different from the saving world_size, prefer this so the
    # warmup region in tokens doesn't silently re-scale.
    p.add_argument("--warmup-tokens", type=int, default=None,
                   help="Warmup duration in tokens. If given, overrides "
                        "--warmup-steps. Preferred for world-size-invariant "
                        "resume.")

    # Optim — accept both --accum (original) and --grad-accum (preflight doc)
    p.add_argument("--peak-lr", type=float, default=DEFAULTS["peak_lr"])
    p.add_argument("--min-lr", type=float, default=DEFAULTS["min_lr"])
    p.add_argument("--micro-batch", type=int, default=DEFAULTS["micro_batch"])
    p.add_argument("--accum", "--grad-accum", type=int, default=DEFAULTS["accum"])
    p.add_argument("--seq-len", type=int, default=DEFAULTS["seq_len"])

    # Checkpointing — preflight doc's --checkpoint-every / --submission-every
    # aliases alongside original names.
    p.add_argument("--full-ckpt-every-steps", "--checkpoint-every", type=int,
                   default=DEFAULTS["full_ckpt_every_steps"])
    p.add_argument("--submission-ckpt-every-steps", "--submission-every",
                   type=int, default=DEFAULTS["submission_ckpt_every_steps"])
    # Token-based cadences. When >0, take precedence over the step-based
    # flags above: the save fires when tokens_consumed crosses a multiple
    # of the cadence during an optimizer step. World-size-invariant —
    # 2B tokens is 2B tokens whether you're on 2 ranks or 8. Recommended
    # for the main run because step-based cadences on 8xB200 cover 4x more
    # training per ckpt than on 2xB200.
    p.add_argument("--full-ckpt-every-tokens", type=int,
                   default=DEFAULTS["full_ckpt_every_tokens"],
                   help="If >0, fire full ckpt when tokens_consumed crosses "
                        "a multiple of this value. Overrides --checkpoint-every.")
    p.add_argument("--submission-ckpt-every-tokens", "--submission-every-tokens",
                   type=int,
                   default=DEFAULTS["submission_ckpt_every_tokens"],
                   help="If >0, fire submission ckpt when tokens_consumed "
                        "crosses a multiple of this value. Overrides "
                        "--submission-every.")
    p.add_argument("--keep-last-n-full", type=int,
                   default=DEFAULTS["keep_last_n_full"])
    # Original smoke_ddp alias — sets both full and submission cadence at once.
    p.add_argument("--ckpt-every", type=int, default=None,
                   help="Alias: sets full_ckpt_every_steps AND submission")

    # Loader
    p.add_argument("--n-concurrent-shards", type=int,
                   default=DEFAULTS["n_concurrent_shards"])
    p.add_argument("--prefetch-ahead", type=int, default=DEFAULTS["prefetch_ahead"])
    p.add_argument("--cache-retain", type=int, default=DEFAULTS["cache_retain"])
    p.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    p.add_argument("--n-spare-shards", type=int, default=DEFAULTS["n_spare_shards"])
    # Token budgets. Playlist-tokens sizes the shard playlist (how much data
    # to enumerate). Total-tokens sizes the cosine LR schedule. Stop-at-tokens
    # triggers a soft exit with a final full ckpt + submission + probe once
    # cumulative tokens_consumed reaches the threshold. All three can differ:
    # a 150B-shaped schedule that stops at 50B consumes a 150B playlist only
    # as far as it needs to.
    p.add_argument("--playlist-tokens", "--target-tokens",
                   dest="playlist_tokens", type=int,
                   default=DEFAULTS["playlist_tokens"],
                   help="Sizes the shard playlist. --target-tokens is the "
                        "deprecated alias (warn-on-use).")
    p.add_argument("--total-tokens", type=int,
                   default=DEFAULTS["total_tokens"],
                   help="Sizes the cosine LR schedule (peak_lr → min_lr "
                        "over this many tokens).")
    p.add_argument("--stop-at-tokens", type=int,
                   default=DEFAULTS["stop_at_tokens"],
                   help="Soft exit when cumulative tokens_consumed >= this. "
                        "Triggers final full ckpt + submission + probe + "
                        "exit 0. 0 = disabled.")
    p.add_argument("--keep-last-n-submissions", type=int,
                   default=DEFAULTS["keep_last_n_submissions"],
                   help="Rolling retention of submission checkpoints. Any "
                        "submission with a sibling .PINNED marker is kept "
                        "regardless of rolling window position.")

    # Stack toggles — Teutonic-III defaults Liger OFF + compile OFF + sdpa.
    # Liger support for Gemma4 is unverified; FA2 may not compile cleanly
    # against Gemma4 in every flash-attn build; sdpa is the eval-server's
    # known-good path.
    p.add_argument("--use-liger", dest="use_liger", action="store_true")
    p.add_argument("--no-liger", dest="use_liger", action="store_false")
    p.add_argument("--use-compile", dest="use_compile", action="store_true")
    p.add_argument("--no-compile", dest="use_compile", action="store_false")
    p.set_defaults(use_liger=False, use_compile=False)
    p.add_argument("--attn-impl", default="sdpa",
                   choices=["flash_attention_2", "sdpa", "eager"])

    # Logging
    p.add_argument("--log-every", type=int, default=DEFAULTS["log_every"])

    args = p.parse_args()

    if "--target-tokens" in sys.argv:
        print("WARNING: --target-tokens is deprecated; use --playlist-tokens. "
              "The old name will continue to work for one release.",
              file=sys.stderr, flush=True)

    if args.ckpt_every is not None:
        args.full_ckpt_every_steps = args.ckpt_every
        args.submission_ckpt_every_steps = args.ckpt_every

    train(args)


if __name__ == "__main__":
    main()
