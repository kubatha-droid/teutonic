"""
Production training entry point for Teutonic Subnet 3 (Teutonic-VIII).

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
- torch.compile: OFF by default; distill-v1 runs turn it ON via --use-compile
  (the primer's hyperparameter table commits to compile ON for the student)

Design invariants:
- Wrap order is Liger -> DDP -> torch.compile (checkpoint.unwrap_model
  asserts this). Distill-v1 keeps Liger OFF and compile ON — DDP -> compile.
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
import contextlib
import datetime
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
from distill_v1 import (
    DetectionMonitor,
    EmaTracker,
    KingSabotageSuspected,
    StepTimer,
    TeacherMisloaded,
    build_frozen_king,
    build_teacher,
    distill_loss,
)

torch._dynamo.config.capture_scalar_outputs = True


# Gemma 4 tokenizer's BOS token id. MANDATORY prepend for the Hippius v2
# English-only web-scrape shards — skipping costs teacher ~1 nat of fake
# loss (confirmed via scripts/bos_probe.py, committed in c9f3c59).
BOS_ID = 2


def _apply_bos_prepend(ids: torch.Tensor, device: torch.device
                       ) -> tuple[torch.Tensor, torch.Tensor]:
    """Build (input_ids, labels) from a raw shard batch under the BOS-prepend
    convention: input_ids = [BOS, raw[:-1]], labels = raw. Sequence length
    preserved; the last raw token is dropped from the conditioning prefix
    (but still predicted by the penultimate position via standard
    shift-by-one). Matches scripts/bos_probe.py exactly."""
    bos = torch.full((ids.size(0), 1), BOS_ID, dtype=ids.dtype, device=device)
    input_ids = torch.cat([bos, ids[:, :-1]], dim=1)
    labels = ids
    return input_ids, labels


@torch.no_grad()
def _preflight_nll(module: torch.nn.Module,
                   input_ids: torch.Tensor,
                   labels: torch.Tensor,
                   device: torch.device) -> float:
    """Run `module` (student or teacher) on a single batch and return the
    shifted mean NLL. Used for identity-sanity probes before training:
      - teacher_loss_step0: catches a misloaded teacher
      - student_loss_step0: catches a king-identity mismatch
        (primer's seed429 king vs dashboard's conanedoAI — same king_hash
        claim must agree with measured loss to within noise)."""
    if device.type == "cuda":
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = module(input_ids=input_ids).logits
    else:
        logits = module(input_ids=input_ids).logits
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, :-1]
    V = shift_logits.size(-1)
    nll = torch.nn.functional.cross_entropy(
        shift_logits.reshape(-1, V), shift_labels.reshape(-1)
    )
    return float(nll.item())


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
    "king_dir": "unconst/Teutonic-VIII",
    # paths
    "shard_cache_dir": "~/teutonic/shard_cache",
    "eval_shards_config": "~/teutonic/eval_shards.json",
    # logging
    "log_every": 10,
    "log_every_timer": 20,
    # --- distill-v1 specifics ---
    # LR schedule: "cosine" (legacy) or "wsd" (constant + linear cooldown).
    # Distill-v1 uses wsd.
    "schedule": "cosine",
    "cooldown_tokens": 0,      # only used for schedule="wsd"; 0 => no cooldown
    # Distillation knobs (only active for --phase fresh-from-king).
    "distill_alpha": 0.9,
    "distill_temp": 2.0,
    "topk_teacher": 64,
    "king_anchor_beta": 0.05,
    "king_anchor_temp": 1.0,
    "logit_softmax_dtype": "fp32",   # "fp32" or "bf16"
    "kl_normalization": "none",      # "none" or "zscore"
    "probe_batch_size": 16,          # preflight NLL batch; lower for <192 GB GPUs
    "ema_decay": 0.9995,
    "ema_device": "cpu",             # "cpu" (save VRAM) or "cuda" (faster updates)
    "teacher_tp": 2,
    "teacher_path": "",              # A4B local snapshot
    "teacher_fallback_path": "",     # E4B local snapshot (optional)
    "king_repo": "",                 # e.g. "seed429/Teutonic-III-9"
    "king_revision": "",             # HF revision sha
    "bos_prepend": True,
    # wd default gets rewritten to 0.01 under --phase fresh-from-king in main()
    # to avoid silent misfire; --weight-decay acts only as an override.
    "weight_decay": 0.1,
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


# Per-arch invariants that the model's loaded config must satisfy. Used by
# assert_arch_config() to halt training before the loop if the king config
# doesn't match the family we're running. Step 14c will layer the full
# 8-key validator-gate-match check on top, sourced from the king's actual
# loaded config rather than these hardcoded fragments.
ARCH_INVARIANTS: dict[str, dict[str, object]] = {
    "qwen3": {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "tie_word_embeddings": True,
    },
    "gemma3": {
        "architectures": ["Gemma4ForCausalLM"],
        "model_type": "gemma4_text",
        "tie_word_embeddings": True,
    },
}


def detect_arch_family(cfg) -> str:
    """Return supported arch family for a given HF config: 'qwen3' or 'gemma3'.

    Raises RuntimeError on unsupported model_type."""
    mt = getattr(cfg, "model_type", "") or ""
    if mt.startswith("qwen3"):
        return "qwen3"
    if "gemma" in mt:
        return "gemma3"
    raise RuntimeError(
        f"unsupported model_type {mt!r}; expected qwen3 or gemma family"
    )


def assert_arch_config(cfg, rank: int) -> None:
    """Halt if the loaded config doesn't match a supported arch family's
    invariants (architectures, model_type, tie_word_embeddings). The full
    validator-gate-match check (8 keys against king's actual config) is
    layered in Step 14c as a separate function."""
    family = detect_arch_family(cfg)
    inv = ARCH_INVARIANTS[family]
    mismatches = []
    for k, expected in inv.items():
        actual = getattr(cfg, k, None)
        if isinstance(expected, list):
            actual_list = list(actual) if actual else []
            if actual_list != expected:
                mismatches.append((k, actual_list, expected))
        else:
            if actual != expected:
                mismatches.append((k, actual, expected))
    if mismatches:
        if rank == 0:
            for k, actual, expected in mismatches:
                print(f"ARCH MISMATCH: {k}: got={actual!r} expected={expected!r}",
                      flush=True)
        raise RuntimeError(
            f"config doesn't match {family} arch invariants "
            f"({len(mismatches)} mismatches). Training would produce submissions "
            f"the validator silently rejects."
        )
    log(rank, f"arch check: PASS (family={family})")


def setup_distributed(device_kind: str):
    """Return (rank, world_size, local_rank, torch.device).

    device_kind: "cuda" for production (DDP/nccl from torchrun env);
                 "cpu" for single-process sanity (no dist)."""
    if device_kind == "cpu":
        return 0, 1, 0, torch.device("cpu")
    if not dist.is_initialized():
        # 30-min process-group timeout — overrides PyTorch's 10-min default.
        # Teacher snapshot loads on slow disks or NCCL warmup after init can
        # exceed 10 min on 8×B200 during first-time reads; primer's
        # NCCL_TIMEOUT env var does NOT affect this (it's NCCL-internal, not
        # PyTorch process-group). Must be set here.
        dist.init_process_group(
            backend="nccl",
            timeout=datetime.timedelta(minutes=30),
        )
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank, torch.device(f"cuda:{local_rank}")


def log(rank: int, msg: str) -> None:
    if rank == 0:
        print(msg, flush=True)


def apply_liger_to_model(cfg, **kwargs) -> str:
    """Dispatch Liger kernel application based on architecture family.

    Returns the family string for caller logging."""
    family = detect_arch_family(cfg)
    if family == "qwen3":
        from liger_kernel.transformers import apply_liger_kernel_to_qwen3
        apply_liger_kernel_to_qwen3(**kwargs)
    elif family == "gemma3":
        from liger_kernel.transformers import apply_liger_kernel_to_gemma3_text
        apply_liger_kernel_to_gemma3_text(**kwargs)
    else:
        raise RuntimeError(f"no Liger dispatch for arch family {family!r}")
    return family


def build_model(args, rank: int, local_rank: int, device: torch.device):
    """Load model, apply Liger (CUDA), wrap in DDP, then compile.

    Wrap order — Liger (in place) -> DDP -> compile — is what
    checkpoint.unwrap_model expects. Do not reorder.

    Liger is now applied AFTER cfg load so the dispatch can pick the right
    family (qwen3 / gemma3) based on the king's model_type."""
    is_cuda = device.type == "cuda"

    cfg = AutoConfig.from_pretrained(os.path.expanduser(args.king_dir))
    cfg.use_cache = False
    assert_arch_config(cfg, rank)

    if args.use_liger and is_cuda:
        family = apply_liger_to_model(
            cfg,
            rope=True, rms_norm=True, geglu=True,
            cross_entropy=False,
            fused_linear_cross_entropy=True,
        )
        log(rank, f"Applied Liger patches (family={family})")
    elif args.use_liger and not is_cuda:
        log(rank, "Liger skipped (CPU mode)")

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

    # Gradient checkpointing (opt-in via --gradient-checkpointing).
    # Trades ~20-30% compute for ~50% activation memory savings. Required
    # when teacher+king+student+optimizer peak exceeds B200's 178 GB at
    # mb=8 (v9 OOM'd by ~8 GB during backward). With --king-anchor-beta 0
    # the king isn't loaded (saves ~18 GB) and checkpointing becomes
    # unnecessary at mb=8, so default is OFF.
    if is_cuda and args.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        assert model.is_gradient_checkpointing, \
            "gradient_checkpointing_enable() did not stick on this model"
        log(rank, "gradient checkpointing: ENABLED (use_reentrant=False)")
    elif is_cuda:
        log(rank, "gradient checkpointing: disabled")

    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    # DDP wrap (CUDA only, and only in a distributed launch).
    if is_cuda and dist.is_available() and dist.is_initialized():
        model = DDP(model, device_ids=[local_rank],
                    gradient_as_bucket_view=True,
                    static_graph=True,
                    bucket_cap_mb=200)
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
                 warmup_tokens: int, total_tokens: int,
                 schedule: str = "cosine",
                 cooldown_tokens: int = 0) -> float:
    """Token-driven LR schedule. Supports:
      "cosine": linear warmup → cosine decay to min_lr over total_tokens.
      "wsd":    linear warmup → constant peak_lr → linear cooldown to min_lr
                over the last `cooldown_tokens` of total_tokens.

    Decoupling LR from step count means the curve is invariant across
    world-size changes: a 2x→8x resume lands on the same LR at the same
    cumulative tokens."""
    if tokens_consumed < warmup_tokens:
        return peak_lr * tokens_consumed / max(1, warmup_tokens)

    if schedule == "wsd":
        cooldown_tokens = max(0, int(cooldown_tokens))
        constant_end = max(warmup_tokens, total_tokens - cooldown_tokens)
        if tokens_consumed <= constant_end:
            return peak_lr
        if cooldown_tokens == 0 or tokens_consumed >= total_tokens:
            return min_lr
        progress = (tokens_consumed - constant_end) / cooldown_tokens
        progress = min(max(progress, 0.0), 1.0)
        return peak_lr + (min_lr - peak_lr) * progress

    # cosine (legacy default)
    progress = (tokens_consumed - warmup_tokens) / max(1, total_tokens - warmup_tokens)
    progress = min(progress, 1.0)
    cos = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (peak_lr - min_lr) * cos


# ==========================================================================
# Playlist loading / generation
# ==========================================================================

def load_or_create_playlist(args, rank: int, world_size: int) -> ShardPlaylist:
    """Load the shard playlist; generate on rank 0 if absent.

    Correctness invariant: ALL ranks must hit the same collective the same
    number of times. Prior code had an early-return `if playlist_path.exists()`
    that bypassed the barrier for ranks arriving after rank-0 wrote the
    file mid-generation; the late-arriving ranks raced past the barrier,
    reached DDP init, and deadlocked because rank 0 was still at the
    barrier. Fixed by folding the existence check into the rank-0 block so
    the barrier is unconditional for every rank."""
    out_dir = Path(args.out_dir)
    playlist_path = Path(args.playlist_path) if args.playlist_path else out_dir / "shard_order.json"

    if rank == 0 and not playlist_path.exists():
        log(rank, f"no playlist at {playlist_path}; generating (seed={args.seed})")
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
    # Barrier fires on every rank, every time. Ranks that skipped generation
    # block here until rank 0 has finished writing the playlist file.
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    log(rank, f"loading playlist from {playlist_path}")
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
    _fused_optim = (device.type == "cuda")  # ~2-3× faster on CUDA
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.peak_lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
        fused=_fused_optim,
    )
    log(rank, f"optimizer: AdamW(lr={args.peak_lr}, betas=(0.9,0.95), "
              f"wd={args.weight_decay}, fused={_fused_optim})")

    # ---- Resume ------------------------------------------------------
    # Returns (step, tokens_consumed, base_seed, ema). Any of the last three
    # can be None for legacy ckpts; callers fill in fallbacks.
    (start_step, start_tokens, start_base_seed,
     start_ema_sd) = load_latest_checkpoint(
        out_dir, model, optimizer, loader, rank, world_size, device,
        base_seed_fallback=args.seed,
    )
    # base_seed is persisted so future resumes can synthesize RNG for new
    # ranks on a world-size-up change. If legacy ckpt lacks it, fall back
    # to current CLI --seed (with a warn logged by load_latest_checkpoint).
    base_seed = start_base_seed if start_base_seed is not None else int(args.seed)

    # ---- Distill-v1: teacher + frozen king + EMA + detection --------
    # Distill is signaled by --teacher-path. That flag is mandatory under
    # --phase fresh-from-king (validated in main), and on --phase resume the
    # wrapper script is expected to pass the same teacher path. If a plain
    # --phase fresh or --phase resume is used without teacher, we fall
    # through to the legacy training path.
    is_distill = bool(args.teacher_path)
    teacher = None
    teacher_tag = ""
    king_frozen = None
    ema = None
    detection = None
    timer = StepTimer(device, report_every=args.log_every_timer)

    if is_distill:
        log(rank, f"distill-v1: loading teacher from {args.teacher_path} "
                  f"(tp={args.teacher_tp}, fallback={args.teacher_fallback_path or 'none'})")
        teacher, teacher_tag = build_teacher(
            primary_path=os.path.expanduser(args.teacher_path),
            fallback_path=(os.path.expanduser(args.teacher_fallback_path)
                           if args.teacher_fallback_path else None),
            tp_degree=args.teacher_tp,
            world_size=world_size,
            device=device,
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        )
        log(rank, f"distill-v1: teacher loaded, tag={teacher_tag}")

        if args.king_anchor_beta > 0.0:
            log(rank, f"distill-v1: loading frozen king from {args.king_dir} "
                      f"for anchor loss (beta={args.king_anchor_beta}, T={args.king_anchor_temp})")
            king_frozen = build_frozen_king(
                king_path=os.path.expanduser(args.king_dir),
                device=device,
                dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            )

        ema = EmaTracker(
            model, decay=args.ema_decay,
            device=torch.device(args.ema_device),
        )
        if start_ema_sd is not None:
            ema.load_state_dict(start_ema_sd)
            # FREE the GPU-duplicate EMA: checkpoint.py's torch.load uses
            # map_location=str(device) which ends up placing even CPU-
            # originated EMA tensors on the GPU. After ema.load_state_dict
            # copies values into the CPU shadow, the original GPU duplicates
            # are still referenced through start_ema_sd. Without this free,
            # ~13 GB of GPU memory is ghost-held → caused OOM on the
            # first post-resume backward (observed 2026-04-23 after a
            # hardware-swap resume).
            del start_ema_sd
            if device.type == "cuda":
                torch.cuda.empty_cache()
            log(rank, f"distill-v1: EMA restored from checkpoint "
                      f"(decay={args.ema_decay}, device={args.ema_device}) "
                      f"[freed GPU duplicate]")
        else:
            log(rank, f"distill-v1: EMA initialized fresh from live weights "
                      f"(decay={args.ema_decay}, device={args.ema_device})")

        detection = DetectionMonitor(
            out_dir=out_dir,
            king_short_rev=(args.king_revision[:12] if args.king_revision
                            else "unknown"),
            teacher_tag=teacher_tag,
        )

    # ---- Preflight sanity checks (distill only) ---------------------
    # Two forwards on the first batch, both BEFORE compile warmup:
    #  (1) teacher_loss_step0 — catches a misloaded teacher
    #      (tag-specific bounds enforced via DetectionMonitor → raises
    #       TeacherMisloaded on out-of-band).
    #  (2) student_loss_step0 — catches a king-identity mismatch. The
    #      dashboard-claimed king_hash equivalence between the primer's
    #      seed429/Teutonic-III-9 and the current conanedoAI/Teutonic-III-25
    #      must show up as a measured student NLL near the previous king's
    #      measured 2.9395. Warn (do NOT auto-abort) if outside ±0.05 —
    #      the user wants to investigate before aborting, not have the
    #      run halt autonomously.
    if is_distill and detection is not None and teacher is not None and start_step == 0:
        log(rank, "distill-v1: preflight (teacher_bounds="
                  f"{detection.TEACHER_BOUNDS.get(teacher_tag)} for "
                  f"tag={teacher_tag})")
        pre_probe = loader.get_state()
        # Capture which shards the probe batch is drawn from BEFORE the draw.
        probe_active_shard_ids = [s.shard_id for s in loader.active_shards]
        log(rank, f"distill-v1: probe_active_shard_ids={probe_active_shard_ids}")
        # PROBE BATCH SIZE is decoupled from training args.micro_batch. With
        # 4 active shards rotating, batches of 16 cover all shards evenly
        # and give a stable mean; a smaller probe batch (e.g., training
        # mb=8) would introduce shard-specific variance that triggers
        # false-positive TeacherMisloaded aborts (observed: mb=8 probe =
        # 2.673, mb=16 probe = 2.493 on the same [1235, 950, 283, 1118]
        # shard set). The probe runs under no_grad with no optimizer state
        # allocated yet, so VRAM cost is bounded and batch-size-invariant.
        # On 96 GB GPUs (e.g., RTX 6000 Pro Blackwell), the cross_entropy
        # over [B*T, V=262144] in fp32 needs B*32 GB transient — drop to
        # B=4 there. Default 16 is sized for B200 (192 GB) and B300 (288 GB).
        PROBE_BATCH_SIZE = args.probe_batch_size
        probe_ids = loader.next_batch(PROBE_BATCH_SIZE).to(device, non_blocking=True)
        probe_input, probe_labels = (_apply_bos_prepend(probe_ids, device)
                                     if args.bos_prepend
                                     else (probe_ids, probe_ids))
        # (1) Teacher identity probe.
        teacher_loss_step0 = _preflight_nll(
            teacher, probe_input, probe_labels, device,
        )
        log(rank, f"distill-v1: teacher_loss_step0={teacher_loss_step0:.4f} "
                  f"(tag={teacher_tag})")
        # (2) Student (king-identity) probe, same batch.
        student_loss_step0 = _preflight_nll(
            model, probe_input, probe_labels, device,
        )
        log(rank, f"distill-v1: student_loss_step0={student_loss_step0:.4f} "
                  f"(king={args.king_repo}@{args.king_revision[:12] if args.king_revision else 'HEAD'})")
        # Warn-only king-identity sanity. Primer's prior king measured 2.9395;
        # current king claims bit-identical weights. ±0.05 is well inside
        # measurement noise.
        KING_EXPECTED_LO, KING_EXPECTED_HI = 2.89, 2.99
        if not (KING_EXPECTED_LO <= student_loss_step0 <= KING_EXPECTED_HI):
            log(rank, f"WARNING: student_loss_step0={student_loss_step0:.4f} "
                      f"outside [{KING_EXPECTED_LO}, {KING_EXPECTED_HI}] — "
                      f"dashboard's king_hash equivalence claim may be false. "
                      f"Investigate before submitting (run will continue).")
        # Persist to a machine-readable report that the operator can inspect.
        if rank == 0:
            import time as _time
            (out_dir / "preflight_report.json").write_text(json.dumps({
                "timestamp": _time.time(),
                "king_repo": args.king_repo,
                "king_revision": args.king_revision,
                "king_dir": args.king_dir,
                "teacher_path": args.teacher_path,
                "teacher_tag": teacher_tag,
                "teacher_loss_step0": teacher_loss_step0,
                "student_loss_step0": student_loss_step0,
                "probe_active_shard_ids": probe_active_shard_ids,
                "king_expected_range": [KING_EXPECTED_LO, KING_EXPECTED_HI],
                "teacher_expected_range": list(detection.TEACHER_BOUNDS.get(teacher_tag, [])),
                "bos_prepend": args.bos_prepend,
                "micro_batch": args.micro_batch,
                "probe_batch_size": PROBE_BATCH_SIZE,
                "seq_len": args.seq_len,
                "distill_alpha": args.distill_alpha,
                "distill_temp": args.distill_temp,
                "topk_teacher": args.topk_teacher,
                "kl_normalization": args.kl_normalization,
            }, indent=2))
        loader.restore_state(pre_probe)
        # Teacher preflight can raise; student is warn-only.
        detection.teacher_preflight(teacher_loss_step0)

    # ---- Compile warmup (CUDA only, fresh runs) ----------------------
    if args.use_compile and device.type == "cuda" and start_step == 0:
        log(rank, "compile warmup (first pass ~60-90s)...")
        pre_warmup = loader.get_state()
        optimizer.zero_grad(set_to_none=True)
        softmax_dtype = (torch.float32 if args.logit_softmax_dtype == "fp32"
                         else torch.bfloat16)
        for _ in range(args.accum):
            ids = loader.next_batch(args.micro_batch).to(device, non_blocking=True)
            input_ids, labels = (_apply_bos_prepend(ids, device)
                                 if args.bos_prepend else (ids, ids))
            if is_distill:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    t_logits = teacher(input_ids=input_ids).logits
                    t_vals, t_idx = t_logits.topk(args.topk_teacher, dim=-1)
                    del t_logits
                    k_vals = k_idx = None
                    if king_frozen is not None:
                        k_logits = king_frozen(input_ids=input_ids).logits
                        k_vals, k_idx = k_logits.topk(args.topk_teacher, dim=-1)
                        del k_logits
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    s_logits = model(input_ids=input_ids).logits
                loss, _ = distill_loss(
                    s_logits, labels, t_vals, t_idx,
                    alpha=args.distill_alpha, T=args.distill_temp,
                    king_topk_vals=k_vals, king_topk_idx=k_idx,
                    beta=args.king_anchor_beta, T_king=args.king_anchor_temp,
                    softmax_dtype=softmax_dtype,
                    kl_normalization=args.kl_normalization,
                )
                (loss / args.accum).backward()
            else:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(input_ids, labels=labels).loss / args.accum
                loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        loader.restore_state(pre_warmup)
        log(rank, "compile warmup done")

    # ---- Trajectory log path -----------------------------------------
    traj_path = out_dir / f"trajectory_{args.phase}.jsonl"
    if rank == 0 and start_step == 0 and args.phase in ("fresh", "fresh-from-king") \
            and traj_path.exists():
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
        ema_sd = ema.state_dict() if ema is not None else None
        save_checkpoint(out_dir, step, model, optimizer,
                        scheduler_state=step, loader=loader,
                        tokens_consumed=tokens_consumed,
                        base_seed=base_seed,
                        rank=rank, world_size=world_size,
                        ema_state_dict=ema_sd)
        cleanup_old_full_checkpoints(out_dir, keep=args.keep_last_n_full, rank=rank)

    def _save_sub_ckpt() -> None:
        # For distill runs, materialize EMA weights into the submission.
        # Buffers (LayerNorm running stats) come from the live model.
        ema_override = None
        if ema is not None and rank == 0:
            ema_override = ema.materialize_submission_state_dict(
                live_model=model, dtype=torch.bfloat16,
            )
        save_submission_checkpoint(
            out_dir, step, model, rank,
            tokens_trained=tokens_consumed,
            probe_config_from=args.king_dir,
            probe_device=f"cuda:{local_rank}" if device.type == "cuda" else "cpu",
            ema_state_dict_override=ema_override,
        )
        cleanup_old_submissions(
            out_dir, keep_rolling=args.keep_last_n_submissions, rank=rank,
        )

    softmax_dtype = (torch.float32 if args.logit_softmax_dtype == "fp32"
                     else torch.bfloat16)

    while step < args.train_steps:
        step += 1
        # LR at this step = LR at the tokens consumed by the END of this step
        # (matching the original step-indexed behavior where step is 1-indexed
        # when evaluated).
        tokens_after_step = tokens_consumed + global_tokens_per_step
        lr = lr_at_tokens(
            tokens_after_step, args.peak_lr, args.min_lr,
            warmup_tokens, args.total_tokens,
            schedule=args.schedule, cooldown_tokens=args.cooldown_tokens,
        )
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss_sum = 0.0
        step_parts_accum = {"loss_kl": 0.0, "loss_nll": 0.0, "loss_anchor": 0.0}

        for _accum_idx in range(args.accum):
            # DDP no_sync for all but the last microbatch — defers gradient
            # all-reduce until accumulation completes. Without this, ga>1
            # triggers one redundant all-reduce per microbatch (observed:
            # 8× B300 step time inflated 4× — 14s vs single-GPU 3s).
            # Math is unchanged: end-of-step grads byte-identical.
            _is_last_accum = (_accum_idx == args.accum - 1)
            _sync_ctx = (model.no_sync()
                         if (not _is_last_accum and isinstance(model, DDP))
                         else contextlib.nullcontext())
            with _sync_ctx:
                ids = loader.next_batch(args.micro_batch).to(device, non_blocking=True)
                if not first_batch_checked:
                    assert_no_forbidden_tokens(ids, rank, device)
                    first_batch_checked = True

                input_ids, labels = (_apply_bos_prepend(ids, device)
                                     if args.bos_prepend else (ids, ids))

                if is_distill:
                    # Teacher forward (frozen, no_grad, topk).
                    with timer.stage("teacher_fwd"), torch.no_grad():
                        if device.type == "cuda":
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                t_logits = teacher(input_ids=input_ids).logits
                        else:
                            t_logits = teacher(input_ids=input_ids).logits
                        t_vals, t_idx = t_logits.topk(args.topk_teacher, dim=-1)
                        del t_logits
                        k_vals = k_idx = None
                        if king_frozen is not None:
                            if device.type == "cuda":
                                with torch.autocast("cuda", dtype=torch.bfloat16):
                                    k_logits = king_frozen(input_ids=input_ids).logits
                            else:
                                k_logits = king_frozen(input_ids=input_ids).logits
                            k_vals, k_idx = k_logits.topk(args.topk_teacher, dim=-1)
                            del k_logits

                    # Student forward.
                    with timer.stage("student_fwd"):
                        if device.type == "cuda":
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                s_logits = model(input_ids=input_ids).logits
                        else:
                            s_logits = model(input_ids=input_ids).logits

                    # Loss.
                    with timer.stage("loss"):
                        loss, parts = distill_loss(
                            s_logits, labels, t_vals, t_idx,
                            alpha=args.distill_alpha, T=args.distill_temp,
                            king_topk_vals=k_vals, king_topk_idx=k_idx,
                            beta=args.king_anchor_beta,
                            T_king=args.king_anchor_temp,
                            softmax_dtype=softmax_dtype,
                            kl_normalization=args.kl_normalization,
                        )

                    with timer.stage("backward"):
                        (loss / args.accum).backward()

                    step_loss_sum += parts["loss"]
                    step_parts_accum["loss_kl"] += parts["loss_kl"]
                    step_parts_accum["loss_nll"] += parts["loss_nll"]
                    step_parts_accum["loss_anchor"] += parts["loss_anchor"]
                else:
                    # Legacy non-distill path.
                    with timer.stage("student_fwd"):
                        if device.type == "cuda":
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                loss = model(input_ids, labels=labels).loss / args.accum
                        else:
                            loss = model(input_ids, labels=labels).loss / args.accum
                    with timer.stage("backward"):
                        loss.backward()
                    step_loss_sum += loss.item() * args.accum

                win_tokens += args.micro_batch * args.seq_len

        with timer.stage("clip"):
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            ).item()
        with timer.stage("optimizer"):
            optimizer.step()

        # Token counter advances only after optimizer.step() returns. A
        # microbatch that merely accumulated grads doesn't count; only a
        # completed optimizer update does.
        tokens_consumed += global_tokens_per_step

        if ema is not None:
            with timer.stage("ema"):
                ema.update(model)

        step_loss = step_loss_sum / args.accum
        win_loss_sum += step_loss
        win_count += 1
        timer.finish_step()

        # All-reduce loss for logging consistency.
        if dist.is_available() and dist.is_initialized():
            loss_tensor = torch.tensor(step_loss, device=device)
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.AVG)
            step_loss_avg = loss_tensor.item()
        else:
            step_loss_avg = step_loss

        if rank == 0:
            traj_entry = {
                "step": step, "lr": lr,
                "tokens": tokens_consumed,
                "loss": step_loss_avg, "grad": grad_norm,
            }
            if is_distill:
                traj_entry.update({
                    "loss_kl": step_parts_accum["loss_kl"] / args.accum,
                    "loss_nll": step_parts_accum["loss_nll"] / args.accum,
                    "loss_anchor": step_parts_accum["loss_anchor"] / args.accum,
                    "teacher_tag": teacher_tag,
                    "kl_normalization": args.kl_normalization,
                })
            with open(traj_path, "a") as f:
                f.write(json.dumps(traj_entry) + "\n")

        # Detection gate (distill only). Raises on abort; caught at main().
        if detection is not None:
            detection.after_step(step, step_loss_avg, grad_norm, lr,
                                 tokens_consumed)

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

        # Timer decomposition (every log_every_timer steps, rank 0 only).
        timer_report = timer.maybe_report()
        if timer_report is not None and rank == 0:
            print(
                f"  [timing ms/step @ step {step}]  "
                + "  ".join(f"{k}={v:.1f}" for k, v in timer_report.items()),
                flush=True,
            )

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
    p.add_argument("--phase", choices=["fresh", "resume", "fresh-from-king"],
                   required=True,
                   help="fresh: legacy from king_dir; resume: from latest ckpt; "
                        "fresh-from-king: distill-v1 from king_repo@king_revision "
                        "with teacher + EMA + detection monitor armed.")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda",
                   help="cuda for production/torchrun; cpu for sanity test")
    p.add_argument("--out-dir", required=True)

    # Model / data
    p.add_argument("--king-dir", default=DEFAULTS["king_dir"])
    p.add_argument("--king-repo", default=DEFAULTS["king_repo"],
                   help="HF repo for fresh-from-king. Resolved via snapshot_download "
                        "(pinned to --king-revision) into a local path that "
                        "overrides --king-dir.")
    p.add_argument("--king-revision", default=DEFAULTS["king_revision"],
                   help="HF commit sha for --king-repo (pin).")
    p.add_argument("--shard-cache-dir", default=DEFAULTS["shard_cache_dir"])
    p.add_argument("--eval-shards-config", default=DEFAULTS["eval_shards_config"])
    p.add_argument("--playlist-path", default=None,
                   help="Override playlist location. Default: {out_dir}/shard_order.json")

    # Distill-v1 teacher + distillation + EMA + detection flags.
    p.add_argument("--teacher-path", default=DEFAULTS["teacher_path"],
                   help="Local path to A4B snapshot. Activates distillation.")
    p.add_argument("--teacher-fallback-path", default=DEFAULTS["teacher_fallback_path"],
                   help="Local path to E4B fallback snapshot (optional).")
    p.add_argument("--teacher-tp", type=int, default=DEFAULTS["teacher_tp"],
                   help="TP degree for primary teacher. Ignored if fallback activates.")
    p.add_argument("--distill-alpha", type=float, default=DEFAULTS["distill_alpha"])
    p.add_argument("--distill-temp", type=float, default=DEFAULTS["distill_temp"])
    p.add_argument("--topk-teacher", type=int, default=DEFAULTS["topk_teacher"])
    p.add_argument("--king-anchor-beta", type=float,
                   default=DEFAULTS["king_anchor_beta"],
                   help="0 disables anchor (frozen king not loaded).")
    p.add_argument("--king-anchor-temp", type=float,
                   default=DEFAULTS["king_anchor_temp"])
    p.add_argument("--logit-dtype-softmax", "--logit-softmax-dtype",
                   dest="logit_softmax_dtype",
                   choices=["fp32", "bf16"],
                   default=DEFAULTS["logit_softmax_dtype"])
    p.add_argument("--probe-batch-size",
                   dest="probe_batch_size",
                   type=int,
                   default=DEFAULTS["probe_batch_size"],
                   help="Preflight NLL batch size. Default 16 sized for "
                        "B200 (192 GB) and B300 (288 GB). Use 4 on 96 GB "
                        "RTX 6000 Pro Blackwell to fit cross_entropy "
                        "temp buffer (~B*32 GB at fp32 over V=262K).")
    p.add_argument("--kl-normalization",
                   dest="kl_normalization",
                   choices=["none", "zscore"],
                   default=DEFAULTS["kl_normalization"],
                   help="Logit normalization before KL: 'none' is the "
                        "production default (student on full-vocab simplex, "
                        "teacher on K-dim slice). 'zscore' z-scores both "
                        "sides over the K-dim slice — strips logit "
                        "magnitude from the loss, focuses gradient on "
                        "ranking transfer. Diagnostic for the teacher/"
                        "student logit-scale-mismatch hypothesis.")
    p.add_argument("--ema-decay", type=float, default=DEFAULTS["ema_decay"])
    p.add_argument("--ema-device", choices=["cpu", "cuda"],
                   default=DEFAULTS["ema_device"])
    p.add_argument("--bos-prepend", dest="bos_prepend", action="store_true")
    p.add_argument("--no-bos-prepend", dest="bos_prepend", action="store_false")
    p.set_defaults(bos_prepend=DEFAULTS["bos_prepend"])
    p.add_argument("--gradient-checkpointing", dest="gradient_checkpointing",
                   action="store_true",
                   help="Enable HF gradient_checkpointing_enable() on the "
                        "student. Saves ~50% activation memory at ~25% "
                        "throughput cost. Required when peak VRAM exceeds "
                        "capacity (e.g., teacher+king+student+optim at mb=8).")
    p.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing",
                   action="store_false")
    p.set_defaults(gradient_checkpointing=False)
    p.add_argument("--schedule", choices=["cosine", "wsd"],
                   default=DEFAULTS["schedule"])
    p.add_argument("--cooldown-tokens", type=int,
                   default=DEFAULTS["cooldown_tokens"],
                   help="WSD cooldown length (tokens). Linear decay from peak_lr "
                        "to min_lr over the last --cooldown-tokens of "
                        "--total-tokens. Only used when --schedule wsd.")
    p.add_argument("--weight-decay", type=float, default=None,
                   help="Override optimizer weight_decay. If unset, "
                        "defaults to 0.01 under --phase fresh-from-king and "
                        "0.1 otherwise.")
    p.add_argument("--log-every-timer", type=int,
                   default=DEFAULTS["log_every_timer"],
                   help="Steps between timing-decomposition reports.")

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

    # Stack toggles — Teutonic-VIII (Qwen3) defaults: Liger ON + compile ON.
    # Qwen3 has clean Liger support (apply_liger_kernel_to_qwen3 verified
    # available in liger-kernel 0.7.0); FA2 is the sweet spot for head_dim=128.
    # Liger support for Gemma4 is unverified; FA2 may not compile cleanly
    # against Gemma4 in every flash-attn build; sdpa is the eval-server's
    # known-good path.
    p.add_argument("--use-liger", dest="use_liger", action="store_true")
    p.add_argument("--no-liger", dest="use_liger", action="store_false")
    p.add_argument("--use-compile", dest="use_compile", action="store_true")
    p.add_argument("--no-compile", dest="use_compile", action="store_false")
    p.set_defaults(use_liger=True, use_compile=True)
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

    # Weight decay: silent-misfire guard. Distill fine-tuning wants wd=0.01,
    # legacy pretraining wants wd=0.1. If the user didn't explicitly pass
    # --weight-decay, pick per phase; otherwise honor the explicit value.
    if args.weight_decay is None:
        args.weight_decay = (0.01 if args.phase == "fresh-from-king"
                             else DEFAULTS["weight_decay"])

    # Resolve --king-repo + --king-revision → local path into --king-dir if
    # provided. Pinned via revision so we can guarantee reproducibility.
    if args.king_repo:
        if not args.king_revision:
            raise SystemExit(
                "--king-repo requires --king-revision (pin to a specific sha)."
            )
        try:
            from huggingface_hub import snapshot_download
            local = snapshot_download(
                repo_id=args.king_repo,
                revision=args.king_revision,
                local_dir=os.path.expanduser(
                    f"~/teutonic/king_candidates/{args.king_revision[:12]}"
                ),
            )
        except Exception as e:
            raise SystemExit(
                f"failed to snapshot_download king {args.king_repo}@"
                f"{args.king_revision[:12]}: {type(e).__name__}: {e}")
        args.king_dir = local

    if args.phase == "fresh-from-king":
        # Mandatory prereqs for distill runs — fail early with a clear message.
        missing = []
        if not args.teacher_path:
            missing.append("--teacher-path")
        if not args.king_dir:
            missing.append("--king-dir (or --king-repo + --king-revision)")
        if missing:
            raise SystemExit(
                f"--phase fresh-from-king requires: {', '.join(missing)}"
            )

    try:
        train(args)
    except (KingSabotageSuspected, TeacherMisloaded) as e:
        print(f"[ABORT] {type(e).__name__}: {e}", flush=True)
        sys.exit(2)


if __name__ == "__main__":
    main()
