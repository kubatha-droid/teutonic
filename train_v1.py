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
    "keep_last_n_full": 3,
    # data
    "n_concurrent_shards": 4,
    "prefetch_ahead": 3,
    "cache_retain": 2,
    "seed": 42,
    "n_spare_shards": 9,
    "target_tokens": 150_000_000_000,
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

    # Shadow: the per-layer mixed-FA2 patch is applied below after load.
    # We also check at this point that a mutually-exclusive combo isn't
    # requested — mixed mode is only meaningful starting from SDPA.
    if args.mixed_attn and args.attn_impl != "sdpa":
        log(rank, f"WARN: --mixed-attn requested with --attn-impl={args.attn_impl}; "
                  "the base impl will be overridden per-layer anyway")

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

    # Apply mixed FA2/SDPA patch BEFORE DDP wrap + compile so the patched
    # config survives wrap. Each layer's self_attn gets its own shallow-
    # copied config with _attn_implementation set to FA2 (sliding layers)
    # or SDPA (full-attention layers, where head_dim=512 exceeds FA2's 256
    # cap).
    if args.mixed_attn:
        from attn_patch import apply_mixed_fa2_sdpa_patch
        counts = apply_mixed_fa2_sdpa_patch(
            model,
            sliding_impl="flash_attention_2",
            full_impl="sdpa",
            logger=lambda m: log(rank, m),
        )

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

def lr_at_step(step: int, peak_lr: float, min_lr: float,
               warmup_steps: int, total_steps: int) -> float:
    if step < warmup_steps:
        return peak_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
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
            target_tokens=args.target_tokens,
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
    start_step = load_latest_checkpoint(
        out_dir, model, optimizer, loader, rank, world_size, device,
    )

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

    while step < args.train_steps:
        step += 1
        lr = lr_at_step(step, args.peak_lr, args.min_lr,
                        args.warmup_steps, args.train_steps)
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

        # Full checkpoint (resume-shaped).
        if step % args.full_ckpt_every_steps == 0:
            log(rank, f"saving full checkpoint at step {step}")
            save_checkpoint(out_dir, step, model, optimizer,
                            scheduler_state=step, loader=loader,
                            rank=rank, world_size=world_size)
            cleanup_old_full_checkpoints(out_dir, keep=args.keep_last_n_full, rank=rank)

        # Submission checkpoint (bf16 weights only).
        if step % args.submission_ckpt_every_steps == 0:
            tokens_trained = step * global_tokens_per_step
            save_submission_checkpoint(
                out_dir, step, model, rank,
                tokens_trained=tokens_trained,
                probe_config_from=args.king_dir,
                probe_device=f"cuda:{local_rank}" if device.type == "cuda" else "cpu",
            )

        if args.stop_at_step and step >= args.stop_at_step:
            log(rank, f"stop-at-step={args.stop_at_step} reached; exiting")
            break

    # Final checkpoint on any exit path (natural end OR --stop-at-step) when
    # the last step wasn't already a ckpt boundary. This is needed so that
    # `--stop-at-step 1900` with `--checkpoint-every 1000` still produces the
    # step-1900 checkpoint (otherwise only step-1000 exists and resume loses
    # 900 steps of progress).
    if step > start_step and step % args.full_ckpt_every_steps != 0:
        log(rank, f"saving final checkpoint at exit step {step}")
        save_checkpoint(out_dir, step, model, optimizer,
                        scheduler_state=step, loader=loader,
                        rank=rank, world_size=world_size)
        save_submission_checkpoint(
            out_dir, step, model, rank,
            tokens_trained=step * global_tokens_per_step,
            probe_config_from=args.king_dir,
            probe_device=f"cuda:{local_rank}" if device.type == "cuda" else "cpu",
        )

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
    p.add_argument("--target-tokens", type=int, default=DEFAULTS["target_tokens"])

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
    p.add_argument("--mixed-attn", action="store_true",
                   help="Post-load patch: sliding-attn layers -> FA2, "
                        "full-attn layers -> SDPA. Gemma-4 specific.")

    # Logging
    p.add_argument("--log-every", type=int, default=DEFAULTS["log_every"])

    args = p.parse_args()

    if args.ckpt_every is not None:
        args.full_ckpt_every_steps = args.ckpt_every
        args.submission_ckpt_every_steps = args.ckpt_every

    train(args)


if __name__ == "__main__":
    main()
