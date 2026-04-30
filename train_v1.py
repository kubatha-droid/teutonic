"""
Production training entry point for Teutonic Subnet 3 (Teutonic-VIII).

Pure-CE full-FT pretraining of a Qwen3 8B king. Distillation paths were
stripped in step 14b; if you need teacher distillation again, restore the
backup branch (backup/main-run-prereqs-pre-viii-cleanup-*).

Pipeline:
  Playlist (seed=42, target=50B tokens, excluded eval shards)
  -> InterleavedShardLoader (4 concurrent shards, rank-aware stride)
  -> Qwen3ForCausalLM ~8B (seed: unconst/Teutonic-VIII, FA2 + bf16)
  -> DDP (auto-FSDP fallback decided at startup; see Step 15 config)
  -> AdamW(betas=0.9/0.95, wd=0.1, fused=False) with WSD schedule
     (warmup 500M / stable / cooldown 2B over total 50B tokens)
  -> Token-indexed cadence: full ckpt every 250M tokens,
     submission ckpt every 500M tokens; world-size-invariant
  -> Local probe_check gate on every submission

Defaults (Teutonic-VIII era, verified on B200):
- king_dir:      unconst/Teutonic-VIII
- attn_impl:     flash_attention_2 (Qwen3 head_dim=128 sweet spot)
- Liger:         ON (apply_liger_kernel_to_qwen3, liger-kernel >= 0.7.0)
- torch.compile: ON (default mode; max-autotune intentionally NOT used)
- AdamW fused:   False — MANDATORY for bf16 + tied embeddings.
                 Fused kernel applies updates to tied tensors twice with
                 mismatched momentum state, corrupting weights. ~2-4%
                 wall-clock penalty accepted.

Design invariants:
- Wrap order: Liger -> DDP -> torch.compile (checkpoint.unwrap_model
  asserts this). Do not reorder.
- RNG is gathered across ranks at every full checkpoint and restored
  per-rank on resume.
- World-size-invariant resume: dataloader cursor (global_seq_idx) +
  base_seed + warmup-tokens are world-size-independent. A 2x->8x resume
  picks up the same training trajectory.
- Loss is all-reduced for logging consistency.
- Atomic checkpoint writes via .tmp + rename; latest.json written LAST.
- Every submission is probed locally; verdict in submission_metadata.json.
- Architecture is asserted via assert_arch_config (qwen3 / gemma3 family
  invariants) before training starts; full validator-gate-match check
  layered in Step 14c.

Launch:
  # 2x B200 preflight smoke (Phase 1, short horizon)
  torchrun --nproc_per_node=2 train_v1.py --phase fresh \\
      --out-dir /persistent/teutonic_run/smoke_2xb200 \\
      --total-steps 3800 --warmup-steps 150 --stop-at-step 1900 \\
      --micro-batch 2 --grad-accum 8 \\
      --peak-lr 5e-5 --min-lr 5e-6

  # Production fresh run (8x B200)
  torchrun --nproc_per_node=8 train_v1.py --phase fresh \\
      --out-dir /persistent/teutonic_run/main_run

  # Resume (any world size)
  torchrun --nproc_per_node=N train_v1.py --phase resume \\
      --out-dir /persistent/teutonic_run/main_run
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
# Step 17 integration. driver.py owns the orchestration of the prep-cycle
# subsystems (coordinator FSM, watchers, candidate pool, R2 background
# uploader, operator gates). train_v1 calls driver entry points at the
# cadence sites; the hot training-loop body is unchanged.
import driver
torch._dynamo.config.capture_scalar_outputs = True


class _StepTimer:
    """Minimal no-op StepTimer replacement after the distill_v1 strip.

    The training loop uses `with timer.stage("xxx"):` and calls
    `timer.finish_step()` / `timer.maybe_report()`. This stub keeps the
    call sites valid without inflicting timing-decomposition overhead;
    `maybe_report()` always returns None so no report is logged.
    """

    def __init__(self, device, report_every):
        self._device = device
        self._report_every = report_every
        self._n = 0

    def stage(self, _name):
        return contextlib.nullcontext()

    def finish_step(self):
        self._n += 1

    def maybe_report(self):
        return None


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
    # LR schedule
    "schedule": "wsd",         # "cosine" or "wsd" (warmup-stable-decay)
    "cooldown_tokens": 0,      # only used for schedule="wsd"; 0 => no cooldown
    # Optional: snapshot_download a specific king revision into king_dir.
    "king_repo": "",                 # e.g. "unconst/Teutonic-VIII"
    "king_revision": "",             # HF revision sha (required if king_repo set)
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


# Validator gate-match keys: validator commit a36e71d enforces strict equality
# on these 8 config fields between submitted model and current king. Mismatch
# means immediate disqualification — assert before training to fail fast.
GATE_KEYS: tuple[str, ...] = (
    "vocab_size",
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "intermediate_size",
    "model_type",
)


def assert_validator_gate_match(our_cfg, king_cfg, rank: int) -> None:
    """Halt training if our model config diverges from king config on any
    validator gate key. Validator (commit a36e71d) requires strict equality
    on these 8 fields; mismatch causes silent disqualification. Better to
    fail loudly at training start than waste hours producing an unscorable
    checkpoint.
    """
    mismatches = []
    for k in GATE_KEYS:
        ours = getattr(our_cfg, k, None)
        kings = getattr(king_cfg, k, None)
        if ours != kings:
            mismatches.append((k, ours, kings))
    if mismatches:
        if rank == 0:
            print("VALIDATOR GATE MISMATCH — submission would be rejected:", flush=True)
            for k, ours, kings in mismatches:
                print(f"  {k}: ours={ours!r} king={kings!r}", flush=True)
        raise RuntimeError(
            f"validator gate-match failed on {len(mismatches)} key(s); "
            f"refusing to start training that would produce unscorable submission"
        )
    if rank == 0:
        print(f"validator gate-match: PASS ({len(GATE_KEYS)} keys aligned with king)",
              flush=True)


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

    Translates the activation-fusion kwarg per family: Qwen3 uses SwiGLU
    (kwarg `swiglu`), Gemma3 uses GeGLU (kwarg `geglu`). Caller passes
    the Qwen3 idiom (`swiglu=True`); dispatcher remaps when routing to
    the Gemma3 path. Without this translation, a fallback to the
    fallback_seed_repo Gemma family would crash on the same kwarg-
    mismatch shape that Step 14a's Liger fix originally caught
    (commit d1fd23e).

    Returns the family string for caller logging."""
    family = detect_arch_family(cfg)
    if family == "qwen3":
        from liger_kernel.transformers import apply_liger_kernel_to_qwen3
        apply_liger_kernel_to_qwen3(**kwargs)
    elif family == "gemma3":
        from liger_kernel.transformers import apply_liger_kernel_to_gemma3_text
        gemma_kwargs = {**kwargs}
        if "swiglu" in gemma_kwargs:
            gemma_kwargs["geglu"] = gemma_kwargs.pop("swiglu")
        apply_liger_kernel_to_gemma3_text(**gemma_kwargs)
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
            rope=True, rms_norm=True, swiglu=True,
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

    # Step 14c: validator gate-match assertion. Re-load king's config from
    # disk and assert our model.config matches on all 8 validator gate keys.
    # Even though our `cfg` above was loaded from the same king_dir, the
    # re-load here defends against:
    #   (a) post-load config mutation (cfg.use_cache = False above is one;
    #       any future tweak in this build path would silently drift),
    #   (b) the resume-from-checkpoint case where model.config came from
    #       disk and may predate a king rotation.
    # Sourced empirically from king_dir so the assertion auto-tracks any
    # within-family king change (Qwen3 -> Qwen3 with new hyperparams).
    king_cfg = AutoConfig.from_pretrained(os.path.expanduser(args.king_dir))
    assert_validator_gate_match(model.config, king_cfg, rank)

    # Gradient checkpointing (opt-in via --gradient-checkpointing).
    # Trades ~20-30% compute for ~50% activation memory savings. Default OFF
    # for Qwen3 8B at mb=2 grad_accum=8 on B200 (peak VRAM fits comfortably);
    # turn on if peak VRAM is constrained on smaller cards.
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

def _unimplemented_callable(name: str):
    """Stub callable that raises NotImplementedError when invoked. Used
    for driver.handle_full_checkpoint's re-eval path: pending_reval can
    only be set when an eval-side process feeds candidates into the
    pool (not yet wired in train_v1's loop), so these stubs are
    unreachable from the training loop. If they ever fire, the message
    points at the next integration step."""
    def _stub(*args, **kwargs):
        raise NotImplementedError(
            f"{name}: candidate re-eval at full-checkpoint not yet wired "
            f"into train_v1; an eval-side process must feed candidates to "
            f"the pool before this path is exercised. See driver.py docs."
        )
    return _stub


def train(args, ctx=None):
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
    # MANDATORY False for bf16 + tied embeddings (Qwen3 8B has tied
    # lm_head / embed_tokens). Fused AdamW applies updates to tied
    # tensors twice with mismatched momentum state, corrupting weights.
    # See BRANCH_STATE.md S2 / Step 14a decision. The YAML field
    # optimizer.fused exists for documentation; code enforces False.
    _fused_optim = False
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
    # Returns (step, tokens_consumed, base_seed). Last two can be None for
    # legacy ckpts; callers fill in fallbacks.
    start_step, start_tokens, start_base_seed = load_latest_checkpoint(
        out_dir, model, optimizer, loader, rank, world_size, device,
        base_seed_fallback=args.seed,
    )
    # base_seed is persisted so future resumes can synthesize RNG for new
    # ranks on a world-size-up change. If legacy ckpt lacks it, fall back
    # to current CLI --seed (with a warn logged by load_latest_checkpoint).
    base_seed = start_base_seed if start_base_seed is not None else int(args.seed)

    timer = _StepTimer(device, report_every=args.log_every_timer)

    # ---- Preflight sanity checks ----------------------------------
    # Identity preflight probes were distill-only (teacher_bounds + king-identity
    # check against the primer's measured 2.9395 NLL). Step 14b stripped them
    # along with the rest of the distillation surface. Step 14c will add the
    # validator-gate-match assertion (8 keys against king's actual config) which
    # is the more important runtime safety check.

    # ---- Compile warmup (CUDA only, fresh runs) ----------------------
    if args.use_compile and device.type == "cuda" and start_step == 0:
        log(rank, "compile warmup (first pass ~60-90s)...")
        pre_warmup = loader.get_state()
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.accum):
            ids = loader.next_batch(args.micro_batch).to(device, non_blocking=True)
            input_ids, labels = ids, ids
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
    if rank == 0 and start_step == 0 and args.phase == "fresh" \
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
        lr = lr_at_tokens(
            tokens_after_step, args.peak_lr, args.min_lr,
            warmup_tokens, args.total_tokens,
            schedule=args.schedule, cooldown_tokens=args.cooldown_tokens,
        )
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss_sum = 0.0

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

                input_ids, labels = ids, ids

                # Pure-CE forward+backward (distillation paths stripped in 14b).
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
            with open(traj_path, "a") as f:
                f.write(json.dumps(traj_entry) + "\n")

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

        # Step 17 driver hooks (rank 0 only — no DDP collective reads).
        if ctx is not None and rank == 0:
            ctx.tokens_consumed = tokens_consumed
            if ctx.stop_requested:
                log(rank, "REQUEST_STOP signal observed; exiting training loop")
                break

        # Full checkpoint (resume-shaped). With ctx wired, driver.handle_
        # full_checkpoint orchestrates save + (conditional) candidate
        # re-eval. The re-eval branch only fires when at least one alive
        # candidate has pending_reval AND ctx.current_king_hash is set —
        # neither is reachable from the training loop alone, so the
        # NotImplementedError stubs are inert in practice.
        if fire_full_ckpt:
            if ctx is not None and rank == 0:
                step_dir = out_dir / f"step_{step:07d}"
                driver.handle_full_checkpoint(
                    ctx,
                    save_fn=lambda: _save_full_ckpt(reason="cadence"),
                    free_training_state_fn=_unimplemented_callable(
                        "free_training_state_fn"),
                    load_king_fn=_unimplemented_callable("load_king_fn"),
                    free_king_fn=_unimplemented_callable("free_king_fn"),
                    download_candidate_fn=_unimplemented_callable(
                        "download_candidate_fn"),
                    load_candidate_fn=_unimplemented_callable(
                        "load_candidate_fn"),
                    free_candidate_fn=_unimplemented_callable(
                        "free_candidate_fn"),
                    eval_pair_fn=_unimplemented_callable("eval_pair_fn"),
                    restore_training_state_fn=_unimplemented_callable(
                        "restore_training_state_fn"),
                    local_workdir=out_dir / "reval_workdir",
                    checkpoint_dir=step_dir,
                    step=step,
                )
                # Heartbeat + operator-facing review on full-ckpt cadence.
                try:
                    driver.write_heartbeat(ctx)
                    driver.update_morning_review(ctx)
                except Exception as e:
                    log(rank, f"WARN: driver heartbeat/review write failed: {e}")
            else:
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

def _dry_run_integration_check(resolved_cfg) -> None:
    """Step 17 dry-run validation. Constructs every prep-cycle subsystem
    via driver.startup() with a no-op R2 transport + no watchers, then
    cleanly shuts down. Confirms the integration plumbing wires together
    without a GPU or live network."""
    import tempfile
    from coordinator import Persistence

    class _NoOpTransport:
        def sync_file(self, lp, k): return True
        def sync_dir(self, ld, kp): return (1, 0)

    class _MemPersist(Persistence):
        def __init__(self): self.snap = None
        def save(self, data): self.snap = data
        def load(self): return self.snap
        def clear(self): self.snap = None

    if resolved_cfg is None:
        run_dir_default = None
    else:
        candidate = resolved_cfg.get("_resolved_teutonic_run_dir")
        run_dir_default = candidate if candidate and Path(candidate).is_dir() else None

    with tempfile.TemporaryDirectory(prefix="teutonic_dryrun_",
                                     dir=run_dir_default) as tmp:
        run_dir = Path(tmp) / "run"
        signal_dir = Path(tmp) / "signals"
        ctx = driver.startup(
            run_dir=run_dir,
            run_name="dry-run",
            signal_dir=signal_dir,
            persistence=_MemPersist(),
            r2_transport=_NoOpTransport(),
            watchers=None,
            full_every_tokens=250_000_000,
            submission_every_tokens=500_000_000,
            total_tokens=50_000_000_000,
        )
        # Exercise the periodic helpers.
        driver.write_heartbeat(ctx)
        driver.update_morning_review(ctx)
        # Clean shutdown.
        driver.shutdown(ctx, timeout_s=5.0)
        print(f"  driver subsystems: coordinator={ctx.coordinator.state.value}, "
              f"pool_alive={len(ctx.pool.alive())}, "
              f"uploader=stopped, watchers=none", flush=True)


def main():
    p = argparse.ArgumentParser()

    # Run mode
    p.add_argument("--phase", choices=["fresh", "resume"],
                   required=False, default=None,
                   help="fresh: train from king_dir; resume: from latest ckpt. "
                        "Required unless --dry-run is passed.")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda",
                   help="cuda for production/torchrun; cpu for sanity test")
    p.add_argument("--out-dir", required=False, default=None)

    # Step 15: single-config-file refactor.
    # --config loads a YAML run-config (see configs/run_template.yaml).
    # CLI flags retain precedence over YAML values, which retain precedence
    # over Python DEFAULTS. --dry-run loads + resolves the config and exits
    # without touching the GPU; --teutonic-run-dir overrides the env-var
    # / YAML default for path templates, with strict precedence
    # (CLI > env > YAML > /persistent/teutonic_run).
    p.add_argument("--config", default=None,
                   help="Path to run-config YAML (e.g. configs/run_template.yaml). "
                        "When supplied, YAML values become the effective defaults "
                        "for any flag not explicitly given on the CLI.")
    p.add_argument("--dry-run", action="store_true",
                   help="Load + resolve config, print plan, exit 0. Does not "
                        "build the model, touch GPUs, or start training.")
    p.add_argument("--teutonic-run-dir", default=None,
                   help="Override the run-state directory used to interpolate "
                        "${TEUTONIC_RUN_DIR} in YAML paths. Precedence (strict): "
                        "this CLI flag > $TEUTONIC_RUN_DIR env var > "
                        "yaml run.teutonic_run_dir_default > /persistent/teutonic_run. "
                        "An explicit CLI flag always wins so a stale env var "
                        "cannot silently capture a run.")

    # Model / data
    p.add_argument("--king-dir", default=DEFAULTS["king_dir"])
    p.add_argument("--king-repo", default=DEFAULTS["king_repo"],
                   help="Optional: HF repo (e.g. unconst/Teutonic-VIII). When set, "
                        "snapshot_download to a local path pinned by --king-revision; "
                        "the resulting path overrides --king-dir.")
    p.add_argument("--king-revision", default=DEFAULTS["king_revision"],
                   help="HF commit sha for --king-repo (pin).")
    p.add_argument("--shard-cache-dir", default=DEFAULTS["shard_cache_dir"])
    p.add_argument("--eval-shards-config", default=DEFAULTS["eval_shards_config"])
    p.add_argument("--playlist-path", default=None,
                   help="Override playlist location. Default: {out_dir}/shard_order.json")

    p.add_argument("--gradient-checkpointing", dest="gradient_checkpointing",
                   action="store_true",
                   help="Enable HF gradient_checkpointing_enable(). Saves "
                        "~50%% activation memory at ~25%% throughput cost. "
                        "Default OFF for Qwen3 8B on B200; enable on "
                        "tighter-VRAM cards.")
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
                   help="Override optimizer weight_decay. Default: "
                        f"{DEFAULTS['weight_decay']}.")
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
    # apply_liger_kernel_to_qwen3 is verified available in liger-kernel 0.7.0;
    # FA2 is the head_dim=128 sweet spot. Gemma3 family fallback exists in
    # apply_liger_to_model() dispatch but is no longer the active arch.
    p.add_argument("--use-liger", dest="use_liger", action="store_true")
    p.add_argument("--no-liger", dest="use_liger", action="store_false")
    p.add_argument("--use-compile", dest="use_compile", action="store_true")
    p.add_argument("--no-compile", dest="use_compile", action="store_false")
    p.set_defaults(use_liger=True, use_compile=True)
    p.add_argument("--attn-impl", default="flash_attention_2",
                   choices=["flash_attention_2", "sdpa", "eager"])

    # Logging
    p.add_argument("--log-every", type=int, default=DEFAULTS["log_every"])

    args = p.parse_args()

    # ---- Step 15: --config + --dry-run handling -----------------------------
    # Load YAML if --config is supplied. The loader applies env-var expansion
    # for ${TEUTONIC_RUN_DIR} (CLI > env > YAML default precedence) and any
    # hardware overrides for the detected GPU arch. We don't auto-merge
    # YAML values into argparse defaults at this stage — Step 16 driver will
    # build the per-run command line from the resolved config. Step 15's
    # job is to make the loader+schema available and unit-tested.
    resolved_cfg = None
    if args.config is not None:
        from config_loader import load_run_config
        resolved_cfg = load_run_config(
            args.config,
            cli_run_dir=args.teutonic_run_dir,
        )
        print(f"loaded run config: {args.config}", flush=True)
        print(f"  resolved TEUTONIC_RUN_DIR: "
              f"{resolved_cfg['_resolved_teutonic_run_dir']}", flush=True)
        if resolved_cfg.get("_resolved_arch"):
            print(f"  detected GPU arch:         "
                  f"{resolved_cfg['_resolved_arch']}", flush=True)

    if args.dry_run:
        print("DRY RUN — config resolved successfully; not starting training.",
              flush=True)
        if resolved_cfg is not None:
            # Print the top-level shape so the operator can eyeball the resolved
            # state without dumping the full structure.
            for section in ("run", "king", "schedule", "optimizer", "batch",
                            "attention", "checkpointing", "submission",
                            "durability"):
                if section in resolved_cfg:
                    print(f"  [{section}] keys: "
                          f"{sorted(resolved_cfg[section].keys()) if isinstance(resolved_cfg[section], dict) else resolved_cfg[section]}",
                          flush=True)
        # Step 17 dry-run integration check: construct + tear down every
        # subsystem the driver wires up, with a no-op R2 transport.
        # Validates the integration plumbing end-to-end without GPU.
        _dry_run_integration_check(resolved_cfg)
        print("all subsystems initialized cleanly; dry-run flag set, exiting cleanly.",
              flush=True)
        return

    # --phase is only required for non-dry-run launches.
    if args.phase is None:
        raise SystemExit("--phase is required (choices: fresh, resume) "
                         "unless --dry-run is given.")
    if args.out_dir is None:
        raise SystemExit("--out-dir is required unless --dry-run is given.")

    if "--target-tokens" in sys.argv:
        print("WARNING: --target-tokens is deprecated; use --playlist-tokens. "
              "The old name will continue to work for one release.",
              file=sys.stderr, flush=True)

    if args.ckpt_every is not None:
        args.full_ckpt_every_steps = args.ckpt_every
        args.submission_ckpt_every_steps = args.ckpt_every

    # Weight decay default. --weight-decay overrides if given.
    if args.weight_decay is None:
        args.weight_decay = DEFAULTS["weight_decay"]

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

    # Step 17 driver integration. Rank-0-only: in distributed runs the
    # coordinator/watchers/uploader run on rank 0 only (one set of
    # subsystems per node, not one per rank). Non-rank-0 workers run
    # train(args) without ctx. Rank is read from torchrun's RANK env var
    # before setup_distributed() inside train().
    is_rank_0 = os.environ.get("RANK", "0") == "0"
    ctx = None
    if is_rank_0:
        ctx = _build_run_context(args, resolved_cfg)

    try:
        train(args, ctx=ctx)
    finally:
        if ctx is not None:
            try:
                driver.shutdown(ctx, timeout_s=300.0)
            except Exception as e:
                print(f"WARN: driver shutdown raised {type(e).__name__}: {e}",
                      flush=True)


def _build_run_context(args, resolved_cfg):
    """Construct the rank-0 driver RunContext for a real launch.
    Wires:
      - JSON-file persistence at <out_dir>/coordinator_state.json
      - R2 transport from durability.r2 config (or no-op if disabled)
      - signals/ directory under teutonic_run_dir
      - No watchers in this commit; production launch wires the king +
        recommit watchers in Step 17.5 / 18 once IP allocation is final.
    """
    from coordinator import Persistence

    class _JsonFilePersist(Persistence):
        def __init__(self, path: Path):
            self.path = path
        def save(self, data) -> None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2, default=str))
            os.replace(tmp, self.path)
        def load(self):
            if not self.path.exists():
                return None
            try:
                return json.loads(self.path.read_text())
            except (json.JSONDecodeError, OSError):
                return None
        def clear(self) -> None:
            try:
                self.path.unlink(missing_ok=True)
            except OSError:
                pass

    class _NoOpTransport:
        def sync_file(self, lp, k): return True
        def sync_dir(self, ld, kp): return (1, 0)

    out_dir = Path(args.out_dir)
    persistence = _JsonFilePersist(out_dir / "coordinator_state.json")

    # R2 transport.
    transport = None
    if resolved_cfg is not None:
        try:
            from r2_uploader import R2Uploader
            transport = R2Uploader.from_config(resolved_cfg)
        except Exception as e:
            print(f"WARN: R2Uploader.from_config failed ({e}); "
                  f"using no-op transport for driver", flush=True)
    if transport is None:
        transport = _NoOpTransport()

    # Resolve teutonic_run_dir for signals/.
    if resolved_cfg is not None:
        run_dir_root = resolved_cfg.get("_resolved_teutonic_run_dir",
                                        str(out_dir))
    else:
        run_dir_root = str(out_dir)
    signal_dir = Path(run_dir_root) / "signals"

    # Cadence from config (with sensible defaults).
    sched = (resolved_cfg or {}).get("schedule") or {}
    ckpt = (resolved_cfg or {}).get("checkpointing") or {}
    full_every = (
        args.full_ckpt_every_tokens
        or ckpt.get("full_every_tokens")
        or 250_000_000
    )
    sub_every = (
        args.submission_ckpt_every_tokens
        or ckpt.get("submission_every_tokens")
        or 500_000_000
    )
    total_tokens = sched.get("total_tokens") or args.total_tokens or 50_000_000_000
    run_name = (resolved_cfg or {}).get("run", {}).get("name") or "teutonic_run"

    ctx = driver.startup(
        run_dir=out_dir,
        run_name=run_name,
        signal_dir=signal_dir,
        persistence=persistence,
        r2_transport=transport,
        watchers=None,
        full_every_tokens=int(full_every),
        submission_every_tokens=int(sub_every),
        total_tokens=int(total_tokens),
    )
    driver.install_request_stop_handler(ctx)
    return ctx


if __name__ == "__main__":
    main()
