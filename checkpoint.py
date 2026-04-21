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
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import save_file

_PROBE_SCRIPT = Path(__file__).resolve().parent / "probe_check.py"
_PROBE_TIMEOUT_S = 300  # validator probe is <30s on B200; 5 min is generous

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
) -> None:
    """Save full checkpoint. All ranks gather RNG; rank 0 writes.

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
                "model": raw.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler_step": scheduler_state,
                "loader": loader.get_state(),
                "all_rng": all_rng,
                "world_size": world_size,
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
) -> int:
    """Restore latest checkpoint, returning step number (0 if no ckpt).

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
        return 0

    ckpt = torch.load(
        ckpt_path_str,
        map_location=str(device),
        weights_only=False,
    )

    assert ckpt["world_size"] == world_size, (
        f"checkpoint was saved with world_size={ckpt['world_size']}, "
        f"current world_size={world_size}; DDP does not support rescale"
    )

    raw = unwrap_model(model)
    raw.load_state_dict(ckpt["model"])

    optimizer.load_state_dict(ckpt["optimizer"])

    rng = ckpt["all_rng"][rank]
    torch.set_rng_state(rng["cpu"].cpu() if hasattr(rng["cpu"], "cpu") else rng["cpu"])
    if torch.cuda.is_available() and rng.get("cuda") is not None:
        cuda_state = rng["cuda"]
        torch.cuda.set_rng_state(
            cuda_state.cpu() if hasattr(cuda_state, "cpu") else cuda_state
        )
    np.random.set_state(tuple(rng["numpy"]))

    loader.restore_state(ckpt["loader"])

    _log(rank, f"resumed from step {ckpt['step']}")
    return int(ckpt["step"])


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
# Submission checkpoint — bf16 weights only, retained permanently
# --------------------------------------------------------------------------

def _run_local_probe(
    safetensors_path: Path, config_from: str, device: str,
) -> dict:
    """Invoke probe_check.py --local on the fresh submission and return the
    parsed JSON verdict. Never raises — any failure is captured as ok=False
    in the returned dict."""
    if not _PROBE_SCRIPT.exists():
        return {"ok": False, "reason": f"probe_check.py missing at {_PROBE_SCRIPT}"}
    cmd = [
        sys.executable, str(_PROBE_SCRIPT),
        "--local", str(safetensors_path),
        "--config-from", config_from,
        "--device", device,
    ]
    try:
        completed = subprocess.run(
            cmd, capture_output=True, text=True,
            timeout=_PROBE_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "reason": f"probe timed out >{_PROBE_TIMEOUT_S}s"}
    except Exception as e:
        return {"ok": False,
                "reason": f"probe invocation failed: {type(e).__name__}: {e}"}

    if completed.returncode not in (0, 1):
        return {
            "ok": False,
            "reason": f"probe subprocess exit {completed.returncode}",
            "stderr_tail": completed.stderr[-500:] if completed.stderr else "",
        }
    for line in completed.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as e:
                return {"ok": False, "reason": f"probe JSON parse failed: {e}"}
            # Keep only the fields the spec mandates plus a few diagnostics.
            return {
                "ok": bool(parsed.get("ok")),
                "reason": parsed.get("reason"),
                "loss_before": parsed.get("loss_before"),
                "loss_after": parsed.get("loss_after"),
                "delta": parsed.get("delta"),
                "attn_impl": parsed.get("attn_impl"),
                "probe_time_s": parsed.get("probe_time_s"),
            }
    return {"ok": False, "reason": "probe returned no JSON output",
            "stderr_tail": completed.stderr[-500:] if completed.stderr else ""}


def save_submission_checkpoint(
    out_dir: str | Path,
    step: int,
    model: torch.nn.Module,
    rank: int,
    tokens_trained: Optional[int] = None,
    extra_metadata: Optional[dict] = None,
    probe_config_from: Optional[str] = None,
    probe_device: str = "cuda:0",
) -> Optional[Path]:
    """Rank 0 writes bf16 weights-only safetensors plus appended metadata.

    If probe_config_from is provided, rank 0 also runs probe_check.py --local
    against the new submission and records the verdict in the metadata file
    under `local_probe_result`. Other ranks block at a barrier until rank 0
    finishes both the write and (if requested) the probe.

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
    state_dict = {
        k: v.detach().to(torch.bfloat16).cpu().contiguous()
        for k, v in raw.state_dict().items()
    }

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

    # Run local probe gate BEFORE appending metadata so the probe result is
    # part of the same committed entry.
    if probe_config_from:
        _log(rank, f"running local probe on step {step} submission...")
        probe_result = _run_local_probe(final, probe_config_from, probe_device)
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
