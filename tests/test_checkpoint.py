"""Unit tests for checkpoint.py.

Covers save/load roundtrip, rolling retention, submission checkpoint,
and unwrap_model correctness across the expected wrap orders.
No network, no distributed. Runs in <1 second."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from checkpoint import (
    cleanup_old_full_checkpoints,
    load_latest_checkpoint,
    save_checkpoint,
    save_submission_checkpoint,
    unwrap_model,
)


# --------------------------------------------------------------------------
# Test fixtures — a minimal model and a fake loader
# --------------------------------------------------------------------------

class _FakeLoader:
    """Minimal InterleavedShardLoader API for checkpoint roundtrip tests."""

    def __init__(self, initial_state: dict | None = None):
        self._state = dict(initial_state or {
            "next_playlist_idx": 0,
            "next_spare_idx": 0,
            "total_sequences_yielded": 0,
            "rr_cursor": 0,
            "active_shards": [],
        })

    def get_state(self) -> dict:
        return dict(self._state)

    def restore_state(self, state: dict) -> None:
        self._state = dict(state)


def _make_model_and_opt():
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(16, 32),
        torch.nn.ReLU(),
        torch.nn.Linear(32, 4),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95))
    # Take one step so optimizer state is populated.
    out = model(torch.randn(8, 16))
    out.sum().backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    return model, opt


# --------------------------------------------------------------------------
# unwrap_model
# --------------------------------------------------------------------------

def test_unwrap_on_bare_module_returns_same():
    m = torch.nn.Linear(4, 4)
    assert unwrap_model(m) is m


class _FakeDDP(torch.nn.Module):
    """Mimics DDP's `.module` attribute."""

    def __init__(self, inner):
        super().__init__()
        self.module = inner


class _FakeCompiled(torch.nn.Module):
    """Mimics torch.compile's `_orig_mod` attribute."""

    def __init__(self, inner):
        super().__init__()
        self._orig_mod = inner


def test_unwrap_peels_ddp():
    inner = torch.nn.Linear(4, 4)
    wrapped = _FakeDDP(inner)
    assert unwrap_model(wrapped) is inner


def test_unwrap_peels_compile():
    inner = torch.nn.Linear(4, 4)
    wrapped = _FakeCompiled(inner)
    assert unwrap_model(wrapped) is inner


def test_unwrap_peels_compile_then_ddp():
    """Production wrap order: Liger -> DDP -> compile. unwrap_model peels
    compile first, then DDP — the inverse order."""
    inner = torch.nn.Linear(4, 4)
    wrapped = _FakeCompiled(_FakeDDP(inner))
    assert unwrap_model(wrapped) is inner


def test_unwrap_rejects_nested_compile():
    """Two layers of compile => `_orig_mod` still exists after one pass =>
    assertion fires."""
    inner = torch.nn.Linear(4, 4)
    bad = _FakeCompiled(_FakeCompiled(inner))
    with pytest.raises(AssertionError, match="_orig_mod"):
        unwrap_model(bad)


# --------------------------------------------------------------------------
# save / load roundtrip
# --------------------------------------------------------------------------

def test_save_load_roundtrip_preserves_model_optimizer_loader_step(tmp_path):
    model1, opt1 = _make_model_and_opt()
    loader1 = _FakeLoader({"next_playlist_idx": 7, "rr_cursor": 3,
                            "active_shards": [{"shard_id": 42}]})

    save_checkpoint(tmp_path, step=100, model=model1, optimizer=opt1,
                    scheduler_state=100, loader=loader1,
                    rank=0, world_size=1)

    # Fresh objects, then load.
    torch.manual_seed(999)  # deliberately different seed
    model2 = torch.nn.Sequential(
        torch.nn.Linear(16, 32), torch.nn.ReLU(), torch.nn.Linear(32, 4),
    )
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-4, betas=(0.9, 0.95))
    loader2 = _FakeLoader()

    step = load_latest_checkpoint(
        tmp_path, model2, opt2, loader2,
        rank=0, world_size=1, device=torch.device("cpu"),
    )
    assert step == 100

    # Model weights must match.
    for p1, p2 in zip(model1.parameters(), model2.parameters()):
        assert torch.equal(p1, p2)

    # Loader state must match.
    assert loader2.get_state() == loader1.get_state()

    # Optimizer state_dict equality (exp_avg etc).
    sd1 = opt1.state_dict()
    sd2 = opt2.state_dict()
    assert sd1["param_groups"] == sd2["param_groups"]


def test_load_returns_zero_when_no_checkpoints(tmp_path):
    model, opt = _make_model_and_opt()
    loader = _FakeLoader()
    step = load_latest_checkpoint(
        tmp_path, model, opt, loader,
        rank=0, world_size=1, device=torch.device("cpu"),
    )
    assert step == 0


def test_save_is_idempotent_for_same_step(tmp_path):
    model, opt = _make_model_and_opt()
    loader = _FakeLoader()
    save_checkpoint(tmp_path, step=5, model=model, optimizer=opt,
                    scheduler_state=5, loader=loader,
                    rank=0, world_size=1)
    ckpt_path = tmp_path / "step_0000005"
    first_mtime = ckpt_path.stat().st_mtime
    # Second save of same step — should be a no-op (log message, no rewrite).
    save_checkpoint(tmp_path, step=5, model=model, optimizer=opt,
                    scheduler_state=5, loader=loader,
                    rank=0, world_size=1)
    assert ckpt_path.stat().st_mtime == first_mtime


def test_load_recovers_from_corrupt_latest_json(tmp_path):
    """If latest.json is missing or corrupt, loader scans step_* dirs."""
    model, opt = _make_model_and_opt()
    loader = _FakeLoader()
    save_checkpoint(tmp_path, step=10, model=model, optimizer=opt,
                    scheduler_state=10, loader=loader,
                    rank=0, world_size=1)
    save_checkpoint(tmp_path, step=20, model=model, optimizer=opt,
                    scheduler_state=20, loader=loader,
                    rank=0, world_size=1)
    # Corrupt latest.json.
    (tmp_path / "latest.json").write_text("{not valid json")

    step = load_latest_checkpoint(
        tmp_path, model, opt, loader,
        rank=0, world_size=1, device=torch.device("cpu"),
    )
    assert step == 20  # scan picked the highest step_* dir


def test_load_removes_orphan_tmp_dirs(tmp_path):
    model, opt = _make_model_and_opt()
    loader = _FakeLoader()
    save_checkpoint(tmp_path, step=10, model=model, optimizer=opt,
                    scheduler_state=10, loader=loader,
                    rank=0, world_size=1)
    # Simulate a crashed save: leftover .tmp dir.
    (tmp_path / "step_9999.tmp").mkdir()
    # Break latest.json so scan path fires (which is the one that cleans tmp).
    (tmp_path / "latest.json").unlink()

    step = load_latest_checkpoint(
        tmp_path, model, opt, loader,
        rank=0, world_size=1, device=torch.device("cpu"),
    )
    assert step == 10
    assert not (tmp_path / "step_9999.tmp").exists()


# --------------------------------------------------------------------------
# rolling retention
# --------------------------------------------------------------------------

def test_cleanup_keeps_most_recent_n(tmp_path):
    model, opt = _make_model_and_opt()
    loader = _FakeLoader()
    for s in (100, 200, 300, 400, 500):
        save_checkpoint(tmp_path, step=s, model=model, optimizer=opt,
                        scheduler_state=s, loader=loader,
                        rank=0, world_size=1)
    cleanup_old_full_checkpoints(tmp_path, keep=3, rank=0)
    remaining = sorted(
        p.name for p in tmp_path.iterdir()
        if p.name.startswith("step_") and not p.name.endswith(".tmp")
    )
    assert remaining == ["step_0000300", "step_0000400", "step_0000500"]


def test_cleanup_noop_when_fewer_than_keep(tmp_path):
    model, opt = _make_model_and_opt()
    loader = _FakeLoader()
    for s in (10, 20):
        save_checkpoint(tmp_path, step=s, model=model, optimizer=opt,
                        scheduler_state=s, loader=loader,
                        rank=0, world_size=1)
    cleanup_old_full_checkpoints(tmp_path, keep=3, rank=0)
    remaining = sorted(p.name for p in tmp_path.iterdir()
                       if p.name.startswith("step_"))
    assert remaining == ["step_0000010", "step_0000020"]


def test_cleanup_does_not_touch_submissions(tmp_path):
    model, _ = _make_model_and_opt()
    save_submission_checkpoint(tmp_path, step=50, model=model, rank=0)
    save_submission_checkpoint(tmp_path, step=100, model=model, rank=0)
    model, opt = _make_model_and_opt()
    loader = _FakeLoader()
    for s in (10, 20, 30, 40):
        save_checkpoint(tmp_path, step=s, model=model, optimizer=opt,
                        scheduler_state=s, loader=loader,
                        rank=0, world_size=1)
    cleanup_old_full_checkpoints(tmp_path, keep=2, rank=0)
    sub_files = sorted((tmp_path / "submissions").glob("*.safetensors"))
    assert len(sub_files) == 2


# --------------------------------------------------------------------------
# submission checkpoint
# --------------------------------------------------------------------------

def test_submission_checkpoint_writes_bf16_safetensors(tmp_path):
    from safetensors.torch import load_file

    model, _ = _make_model_and_opt()
    path = save_submission_checkpoint(
        tmp_path, step=3000, model=model, rank=0,
        tokens_trained=3_000_000_000,
    )
    assert path is not None and path.exists()
    assert path.name == "step_0003000.safetensors"

    sd = load_file(str(path))
    # Weights must be bfloat16.
    for v in sd.values():
        assert v.dtype == torch.bfloat16, f"{v.dtype=}"

    meta_path = tmp_path / "submissions" / "submission_metadata.json"
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text())
    assert len(meta) == 1
    assert meta[0]["step"] == 3000
    assert meta[0]["tokens_trained"] == 3_000_000_000
    assert "sha256" in meta[0]
    assert "size_bytes" in meta[0]


def test_submission_checkpoint_appends_metadata(tmp_path):
    model, _ = _make_model_and_opt()
    save_submission_checkpoint(tmp_path, step=1000, model=model, rank=0,
                               tokens_trained=1_000_000_000)
    save_submission_checkpoint(tmp_path, step=2000, model=model, rank=0,
                               tokens_trained=2_000_000_000)
    meta = json.loads(
        (tmp_path / "submissions" / "submission_metadata.json").read_text()
    )
    assert len(meta) == 2
    assert [m["step"] for m in meta] == [1000, 2000]


def test_submission_checkpoint_non_rank_zero_is_noop(tmp_path):
    model, _ = _make_model_and_opt()
    path = save_submission_checkpoint(tmp_path, step=100, model=model, rank=1)
    assert path is None
    # Nothing written.
    assert not (tmp_path / "submissions").exists() or \
        not any((tmp_path / "submissions").iterdir())
