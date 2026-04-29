"""
Checkpoint save / load for the Teutonic Subnet 3 training pipeline.

Extracted from smoke_ddp.py. Two checkpoint shapes:

1. "Full" checkpoints (save_checkpoint / load_latest_checkpoint) — contain
   model weights + optimizer state + scheduler position + loader state +
   per-rank RNG. Used for resume. Written every FULL_CKPT_EVERY_STEPS.
   Rolling retention: keep the most recent KEEP_LAST_N_FULL, delete older.

2. "Submission" checkpoints (save_submission_checkpoint) — bf16 weights only
   as a single safetensors file, plus a metadata log. For validator submission.
   Written at every submission-cadence boundary and retained permanently
   (50 × ~2 GB = ~100 GB over a 150B run).

Expected model wrap order (assumed by unwrap_model):
    PreTrainedModel ← Liger patches (in-place) ← DDP(device_ids=[local]) ← torch.compile

unwrap_model peels compile's `_orig_mod` first, then DDP's `.module`. This
order is correct when the trainer applies Liger → DDP → compile in that
sequence (which is what smoke_ddp.py and train_v1.py both do). If someone
reorders — e.g., compile before DDP — the unwrap asserts below will fire.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import save_file

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def _log(rank: int, msg: str) -> None:
    if rank == 0:
        print(msg, flush=True)


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """Peel torch.compile then DDP to return the bare PreTrainedModel.

    Raises AssertionError if wrap order wasn't Liger → DDP → compile
    (detected by finding `_orig_mod` or a Module-typed `.module` attribute
    still present after one pass of unwrapping)."""
    raw = model
    if hasattr(raw, "_orig_mod"):          # torch.compile
        raw = raw._orig_mod
    if hasattr(raw, "module") and isinstance(raw.module, torch.nn.Module):
        raw = raw.module                    # DDP
    assert not hasattr(raw, "_orig_mod"), (
        f"unwrap_model: after one pass the model still has `_orig_mod`; "
        f"unexpected wrap order (got type={type(raw).__name__})"
    )
    assert not (hasattr(raw, "module")
                and isinstance(getattr(raw, "module", None), torch.nn.Module)), (
        f"unwrap_model: after one pass the model still has a Module-valued "
        f"`.module` attribute; unexpected wrap order "
        f"(got type={type(raw).__name__})"
    )
    return raw


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content)
    os.replace(tmp, path)


def _sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# Full checkpoint — resume-shaped, DDP-gathered RNG
# --------------------------------------------------------------------------

def save_checkpoint(
    out_dir: str | Path,
    step: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler_state: Any,
    loader,                   # InterleavedShardLoader (has get_state())
    rank: int,
    world_size: int,
    tokens_consumed: Optional[int] = None,
    base_seed: Optional[int] = None,
    ema_state_dict: Optional[dict] = None,
) -> None:
    """Save full checkpoint. All ranks gather RNG; rank 0 writes.

    tokens_consumed is the cumulative token count at this checkpoint, used
    by the tokens-driven cosine schedule.

    base_seed is the master seed (CLI --seed). Persisted so a world-size-up
    resume can deterministically synthesize per-rank RNG states for ranks
    that weren't present in the saved checkpoint (see synthesize_rank_rng).

    ema_state_dict is the EMA shadow-parameter dict (fp32 CPU tensors). None
    disables EMA persistence; loader returns None for this slot on reload.

    Any kwarg may be None for backward compat with older callers; the loader
    will fill in from runtime args with a warn at resume time.

    Layout:
      {out_dir}/step_NNNNNNN.tmp/       during write
      {out_dir}/step_NNNNNNN/state.pt   after atomic rename
      {out_dir}/latest.json             written LAST (points to latest)
    """
    out_dir = Path(out_dir)

    local_rng = {
        "cpu": torch.get_rng_state(),
        "cuda": (torch.cuda.get_rng_state()
                 if torch.cuda.is_available() else None),
        "numpy": list(np.random.get_state()),
    }

    if _is_distributed():
        all_rng: list[Optional[dict]] = [None] * world_size
        dist.all_gather_object(all_rng, local_rng)
    else:
        all_rng = [local_rng]

    if rank == 0:
        tmp_dir = out_dir / f"step_{step:07d}.tmp"
        final_dir = out_dir / f"step_{step:07d}"

        if final_dir.exists():
            _log(rank, f"[save] step {step} already on disk, skipping")
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
        else:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            tmp_dir.mkdir(parents=True)

            raw = unwrap_model(model)

            ckpt = {
                "step": step,
                "tokens_consumed": tokens_consumed,
                "base_seed": base_seed,
                "model": raw.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler_step": scheduler_state,
                "loader": loader.get_state(),
                "all_rng": all_rng,
                "world_size": world_size,
                "ema": ema_state_dict,
            }
            torch.save(ckpt, tmp_dir / "state.pt")
            os.replace(tmp_dir, final_dir)

            latest = {
                "step": step,
                "path": final_dir.name,
                "timestamp": time.time(),
            }
            _atomic_write_text(out_dir / "latest.json", json.dumps(latest, indent=2))

    if _is_distributed():
        dist.barrier()


def load_latest_checkpoint(
    out_dir: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    loader,
    rank: int,
    world_size: int,
    device: torch.device,
    base_seed_fallback: Optional[int] = None,
) -> tuple[int, Optional[int], Optional[int], Optional[dict]]:
    """Restore latest checkpoint, returning
    (step, tokens_consumed, base_seed, ema_state_dict).

    tokens_consumed, base_seed, and ema_state_dict are None if the on-disk
    checkpoint predates their addition. Callers with fallbacks (args.seed
    for base_seed, step × tokens_per_step for tokens_consumed) should fill
    in on None. EMA None means the caller should initialize a fresh EMA
    tracker from live weights.

    base_seed_fallback is used when the ckpt lacks base_seed AND the caller
    needs a value for world-size-up RNG synthesis on the SAME load call
    (e.g., a 2→8 resume from a legacy ckpt). If None and world-size-up
    synthesis is needed, the load will fail loudly rather than quietly pick
    a wrong seed.

    world_size mismatch (saved != current) is allowed: scale-up synthesizes
    RNG states for new ranks via synthesize_rank_rng; scale-down discards
    saved ranks beyond the new world_size.

    Returns (0, None, None, None) when no checkpoint exists.

    Rank 0 determines which checkpoint to load (from latest.json, falling
    back to scanning step_NNNNNNN/ dirs), then broadcasts the path. All
    ranks load the file (small; no need for rank-0 + broadcast of tensors)."""
    out_dir = Path(out_dir)

    ckpt_path: Optional[Path] = None
    if rank == 0:
        latest = out_dir / "latest.json"
        if latest.exists():
            try:
                meta = json.loads(latest.read_text())
                candidate = out_dir / meta["path"] / "state.pt"
                if candidate.exists():
                    ckpt_path = candidate
                else:
                    _log(rank, f"WARN: latest.json points to missing {candidate}")
            except (json.JSONDecodeError, KeyError) as e:
                _log(rank, f"WARN: latest.json corrupt ({e}), scanning")

        if ckpt_path is None:
            candidates = sorted([
                p for p in out_dir.iterdir()
                if p.is_dir() and p.name.startswith("step_")
                and not p.name.endswith(".tmp")
            ])
            # Also remove orphaned .tmp dirs from crashed saves.
            for p in out_dir.iterdir():
                if p.is_dir() and p.name.endswith(".tmp"):
                    _log(rank, f"removing leftover tmp ckpt: {p}")
                    shutil.rmtree(p, ignore_errors=True)
            if candidates:
                ckpt_path = candidates[-1] / "state.pt"
                _log(rank, f"found latest ckpt by scan: {ckpt_path}")
            else:
                _log(rank, "no checkpoints found — starting fresh")

    if _is_distributed():
        obj = [str(ckpt_path) if ckpt_path is not None else ""]
        dist.broadcast_object_list(obj, src=0)
        ckpt_path_str = obj[0]
    else:
        ckpt_path_str = str(ckpt_path) if ckpt_path is not None else ""

    if not ckpt_path_str:
        return 0, None, None, None

    ckpt = torch.load(
        ckpt_path_str,
        map_location=str(device),
        weights_only=False,
    )

    saved_world_size = int(ckpt["world_size"])
    if saved_world_size != world_size:
        _log(rank,
             f"WARN: world_size change on resume: saved={saved_world_size} "
             f"current={world_size}. Per-rank RNG for new ranks will be "
             f"synthesized from base_seed; dataloader positions redistributed "
             f"from global_seq_idx.")

    raw = unwrap_model(model)
    raw.load_state_dict(ckpt["model"])

    optimizer.load_state_dict(ckpt["optimizer"])

    # Base seed: read from ckpt; fall back to caller-provided.
    base_seed_raw = ckpt.get("base_seed")
    if base_seed_raw is None:
        base_seed_raw = base_seed_fallback
        if base_seed_raw is None and world_size > saved_world_size:
            raise RuntimeError(
                "world-size-up resume requires base_seed, but the checkpoint "
                "predates that field and no base_seed_fallback was provided. "
                "Pass base_seed_fallback=args.seed to load_latest_checkpoint."
            )
    base_seed = int(base_seed_raw) if base_seed_raw is not None else None

    # Rank-keyed RNG restore: if this rank is present in saved state, restore
    # bit-identically; otherwise (scale-up) synthesize deterministically from
    # base_seed. Scale-down: saved ranks >= current world_size are ignored.
    rng = _restore_rank_rng(ckpt["all_rng"], rank, base_seed)
    torch.set_rng_state(rng["cpu"].cpu() if hasattr(rng["cpu"], "cpu") else rng["cpu"])
    if torch.cuda.is_available() and rng.get("cuda") is not None:
        cuda_state = rng["cuda"]
        torch.cuda.set_rng_state(
            cuda_state.cpu() if hasattr(cuda_state, "cpu") else cuda_state
        )
    np.random.set_state(tuple(rng["numpy"]))

    loader.restore_state(ckpt["loader"])

    # tokens_consumed may be absent in legacy (pre-Apr-21) checkpoints.
    tokens_raw = ckpt.get("tokens_consumed")
    tokens_consumed = int(tokens_raw) if tokens_raw is not None else None

    # EMA is absent in pre-distill-v1 checkpoints — caller will init fresh.
    ema_sd = ckpt.get("ema")

    _log(rank, f"resumed from step {ckpt['step']} "
               f"(tokens_consumed={tokens_consumed if tokens_consumed is not None else 'LEGACY'}, "
               f"base_seed={base_seed if base_seed is not None else 'LEGACY'}, "
               f"ema={'present' if ema_sd is not None else 'absent'}, "
               f"saved_ws={saved_world_size}, current_ws={world_size})")
    return int(ckpt["step"]), tokens_consumed, base_seed, ema_sd


# --------------------------------------------------------------------------
# Per-rank RNG synthesis + rank-keyed restore (for world-size-change resume)
# --------------------------------------------------------------------------

_GOLDEN = 0x9E3779B9  # 32-bit golden-ratio constant; decorrelates small ranks


def synthesize_rank_rng(base_seed: int, rank: int) -> dict:
    """Deterministic per-rank RNG state for a rank not present in a saved
    checkpoint (world-size-up resume).

    Derivation: `mixed = base_seed XOR (rank * 0x9E3779B9)` — golden-ratio
    XOR spreads small ranks more uniformly than plain `base_seed + rank`,
    which would give highly correlated states at low ranks.

    Returns the `{cpu, cuda, numpy}` dict shape that save_checkpoint gathers
    per rank. cuda is None — the caller reseeds cuda at device-init time
    via `torch.cuda.manual_seed(mixed)` once the rank knows its device.
    """
    mixed = (int(base_seed) ^ (int(rank) * _GOLDEN)) & 0x7FFF_FFFF_FFFF_FFFF
    gen = torch.Generator()
    gen.manual_seed(mixed)
    cpu_state = gen.get_state()
    np_rng = np.random.RandomState(mixed & 0xFFFF_FFFF)
    return {
        "cpu": cpu_state,
        "cuda": None,
        "numpy": list(np_rng.get_state()),
    }


def _restore_rank_rng(all_rng_list: list,
                      rank: int,
                      base_seed: Optional[int]) -> dict:
    """Rank-keyed RNG lookup. If `rank` is within the saved range, return
    saved state bit-identically. Otherwise synthesize deterministically
    from base_seed (requires base_seed be non-None)."""
    if rank < len(all_rng_list) and all_rng_list[rank] is not None:
        return all_rng_list[rank]
    if base_seed is None:
        raise RuntimeError(
            f"rank {rank} >= saved world_size ({len(all_rng_list)}) and "
            f"base_seed is None — cannot synthesize RNG state. Pass "
            f"base_seed_fallback on load, or save checkpoints with base_seed."
        )
    return synthesize_rank_rng(base_seed, rank)


def cleanup_old_full_checkpoints(
    out_dir: str | Path,
    keep: int = 3,
    rank: int = 0,
) -> None:
    """Rank 0: keep the `keep` most-recent full checkpoints, delete older.
    Never touches the submissions/ directory."""
    if rank != 0:
        return
    out = Path(out_dir)
    candidates = sorted([
        p for p in out.iterdir()
        if p.is_dir() and p.name.startswith("step_")
        and not p.name.endswith(".tmp")
    ])
    if len(candidates) <= keep:
        return
    for old in candidates[:-keep]:
        _log(rank, f"cleanup: removing old checkpoint {old.name}")
        shutil.rmtree(old, ignore_errors=True)


# --------------------------------------------------------------------------
# Submission pinning + rolling cleanup
# --------------------------------------------------------------------------

def _pin_marker_path(out_dir: str | Path, step: int) -> Path:
    """Sibling marker file for a submission step. Present means 'keep'."""
    return Path(out_dir) / "submissions" / f"step_{step:07d}.PINNED"


def pin_submission(
    out_dir: str | Path,
    step: int,
    reason: str = "manual",
) -> Path:
    """Mark a submission checkpoint as pinned — cleanup_old_submissions will
    never evict a submission whose sibling marker exists.

    The marker file contains the reason and timestamp in plain text so a
    later debrief can tell why each pinned submission is on disk.

    Intended call sites:
      - after a local LCB gate passes: reason="local_lcb_passed"
      - after a chain submission succeeds: reason="chain_submitted"
      - manual override: reason="manual" (or any free-form string)
    """
    marker = _pin_marker_path(out_dir, step)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(f"reason: {reason}\ntimestamp: {time.time()}\n")
    return marker


def is_pinned(out_dir: str | Path, step: int) -> bool:
    return _pin_marker_path(out_dir, step).exists()


def cleanup_old_submissions(
    out_dir: str | Path,
    keep_rolling: int = 10,
    rank: int = 0,
) -> None:
    """Rank 0: keep the `keep_rolling` most-recent submissions + any pinned.

    A submission with a sibling `.PINNED` marker is retained regardless of
    its rolling-window position. Unpinned submissions outside the rolling
    window are deleted (the .safetensors file). Metadata in
    submission_metadata.json is left intact — it's a historical log, not a
    pointer to live files.
    """
    if rank != 0:
        return
    sub_dir = Path(out_dir) / "submissions"
    if not sub_dir.exists():
        return
    candidates = sorted([
        p for p in sub_dir.iterdir()
        if p.is_file() and p.name.startswith("step_")
        and p.suffix == ".safetensors"
    ])
    if len(candidates) <= keep_rolling:
        return
    to_consider = candidates[:-keep_rolling]
    for old in to_consider:
        # step_NNNNNNN.safetensors -> step_NNNNNNN.PINNED
        marker = sub_dir / f"{old.stem}.PINNED"
        if marker.exists():
            continue
        _log(rank, f"cleanup: removing old submission {old.name} "
                   f"(unpinned, outside rolling-{keep_rolling})")
        try:
            old.unlink()
        except FileNotFoundError:
            pass


# --------------------------------------------------------------------------
# Submission checkpoint — bf16 weights only, retained permanently
# --------------------------------------------------------------------------

def _run_local_probe_inprocess(model: torch.nn.Module) -> dict:
    """Run trainability_probe directly on the (unwrapped) training model.

    Originally this was a subprocess call to probe_check.py --local, but that
    OOM'd because the training process holds the full VRAM (158 GB/B200 at
    batch=8, more at batch=16). A subprocess can't load a second copy of the
    model while the trainer holds the GPU. Running in-process probes the
    exact same weights that were just serialized to disk, costs ~20 MiB of
    scratch memory (probe is 4x256 tokens), and correctly snapshot/restores
    params on exit of trainability_probe's finally block.

    Called only from rank 0 (see save_submission_checkpoint guard)."""
    try:
        from probe_check import trainability_probe  # local import — avoid cycle
    except Exception as e:
        return {"ok": False,
                "reason": f"probe_check import failed: {type(e).__name__}: {e}"}
    try:
        raw = unwrap_model(model)
        result = trainability_probe(raw)
        return {
            "ok": bool(result["ok"]),
            "reason": result["reason"],
            "loss_before": float(result["loss_before"]),
            "loss_after": float(result["loss_after"]),
            "delta": float(result["delta"]),
        }
    except Exception as e:
        return {"ok": False,
                "reason": f"in-process probe raised: {type(e).__name__}: {e}"}


def save_submission_checkpoint(
    out_dir: str | Path,
    step: int,
    model: torch.nn.Module,
    rank: int,
    tokens_trained: Optional[int] = None,
    extra_metadata: Optional[dict] = None,
    probe_config_from: Optional[str] = None,
    probe_device: str = "cuda:0",
    ema_state_dict_override: Optional[dict] = None,
) -> Optional[Path]:
    """Rank 0 writes bf16 weights-only safetensors plus appended metadata.

    If probe_config_from is provided, rank 0 also runs probe_check.py --local
    against the new submission and records the verdict in the metadata file
    under `local_probe_result`. Other ranks block at a barrier until rank 0
    finishes both the write and (if requested) the probe.

    ema_state_dict_override: when given, the submission weights come from
    this dict (already EMA-materialized, typically via
    `EmaTracker.materialize_submission_state_dict(live_model)`). The live
    model is still used by the post-save probe, which wants whichever
    weights are currently resident on the GPU.

    Output:
      {out_dir}/submissions/step_NNNNNNN.safetensors
      {out_dir}/submissions/submission_metadata.json   (list, appended)

    Returns the safetensors path on rank 0, None otherwise.
    """
    if rank != 0:
        if _is_distributed():
            dist.barrier()
        return None

    sub_dir = Path(out_dir) / "submissions"
    sub_dir.mkdir(parents=True, exist_ok=True)

    raw = unwrap_model(model)
    if ema_state_dict_override is not None:
        # EMA-materialized dict is already CPU bf16; keep as-is.
        state_dict = {
            k: (v if v.dtype == torch.bfloat16 else v.to(torch.bfloat16)).cpu().contiguous()
            for k, v in ema_state_dict_override.items()
        }
    else:
        state_dict = {
            k: v.detach().to(torch.bfloat16).cpu().contiguous()
            for k, v in raw.state_dict().items()
        }

    # Strip tied lm_head at save time to match the HF save_pretrained layout
    # (which the seed king uses: 311 tensors, no lm_head). Our state_dict
    # snapshot materializes lm_head.weight as a separate tensor even though
    # it's tied to embed_tokens.weight — writing both wastes ~1.2 GB per
    # submission (262144 × 2304 × 2 bytes) and makes our tensor set differ
    # from the king's. Loaders restoring via from_pretrained or
    # from_config+load_state_dict(strict=False) re-tie lm_head at model
    # init, so dropping it here is semantically identity.
    #
    # Degrades gracefully on toy models with no .config or no
    # tie_word_embeddings attribute (existing tests use nn.Sequential
    # which has neither): no strip, no error.
    cfg = getattr(raw, "config", None)
    if (cfg is not None
            and getattr(cfg, "tie_word_embeddings", False)
            and "lm_head.weight" in state_dict):
        del state_dict["lm_head.weight"]
        _log(rank, f"submission step={step}: stripped tied lm_head.weight "
                   f"(matches king layout; {len(state_dict)} tensors)")

    final = sub_dir / f"step_{step:07d}.safetensors"
    tmp = sub_dir / f"step_{step:07d}.safetensors.tmp"
    save_file(state_dict, str(tmp))
    os.replace(tmp, final)

    entry: dict = {
        "step": step,
        "path": final.name,
        "timestamp": time.time(),
        "sha256": _sha256_file(final),
        "size_bytes": final.stat().st_size,
    }
    if tokens_trained is not None:
        entry["tokens_trained"] = int(tokens_trained)
    if extra_metadata:
        entry.update(extra_metadata)

    # Run in-process probe gate BEFORE appending metadata so the probe
    # result is part of the same committed entry. `probe_config_from` is
    # kept as a truthy gate — its value is unused for in-process probes
    # (we use the resident model's own config).
    if probe_config_from:
        _log(rank, f"running in-process probe on step {step} submission...")
        probe_result = _run_local_probe_inprocess(model)
        entry["local_probe_result"] = probe_result
        if not probe_result.get("ok"):
            log.warning(
                "submission step=%d failed local probe: %s",
                step, probe_result.get("reason"),
            )

    meta_path = sub_dir / "submission_metadata.json"
    meta_list: list = []
    if meta_path.exists():
        try:
            meta_list = json.loads(meta_path.read_text())
        except json.JSONDecodeError:
            log.warning("submission_metadata.json was corrupt; rewriting")
            meta_list = []
    meta_list.append(entry)
    _atomic_write_text(meta_path, json.dumps(meta_list, indent=2))

    _log(rank, f"submission ckpt step={step} written "
               f"({entry['size_bytes']/1e9:.2f} GB, "
               f"probe={'ok' if entry.get('local_probe_result', {}).get('ok') else 'skipped/failed'})")

    if _is_distributed():
        dist.barrier()
    return final
