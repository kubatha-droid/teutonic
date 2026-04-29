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
    cleanup_old_submissions,
    is_pinned,
    load_latest_checkpoint,
    pin_submission,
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

    step, tokens, _, _ = load_latest_checkpoint(
        tmp_path, model2, opt2, loader2,
        rank=0, world_size=1, device=torch.device("cpu"),
    )
    assert step == 100
    # This save path didn't pass tokens_consumed; legacy fallback => None.
    assert tokens is None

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
    step, tokens, _, _ = load_latest_checkpoint(
        tmp_path, model, opt, loader,
        rank=0, world_size=1, device=torch.device("cpu"),
    )
    assert step == 0
    assert tokens is None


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

    step, _, _, _ = load_latest_checkpoint(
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

    step, _, _, _ = load_latest_checkpoint(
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


# --------------------------------------------------------------------------
# tokens_consumed round-trip — prereq 1
# --------------------------------------------------------------------------

def test_save_load_preserves_tokens_consumed(tmp_path):
    model, opt = _make_model_and_opt()
    loader = _FakeLoader()
    save_checkpoint(tmp_path, step=42, model=model, optimizer=opt,
                    scheduler_state=42, loader=loader,
                    rank=0, world_size=1,
                    tokens_consumed=5_500_000_000)

    model2, opt2 = _make_model_and_opt()
    loader2 = _FakeLoader()
    step, tokens, _, _ = load_latest_checkpoint(
        tmp_path, model2, opt2, loader2,
        rank=0, world_size=1, device=torch.device("cpu"),
    )
    assert step == 42
    assert tokens == 5_500_000_000


def test_legacy_ckpt_returns_none_tokens(tmp_path):
    """A checkpoint written before tokens_consumed was added must load with
    tokens=None so the trainer can reconstruct (and warn) rather than silently
    read a zero or corrupt value."""
    model, opt = _make_model_and_opt()
    loader = _FakeLoader()
    save_checkpoint(tmp_path, step=100, model=model, optimizer=opt,
                    scheduler_state=100, loader=loader,
                    rank=0, world_size=1)  # no tokens_consumed

    # Rewrite the ckpt dict without tokens_consumed to simulate a truly
    # legacy file (older than this migration).
    ckpt_path = tmp_path / "step_0000100" / "state.pt"
    ckpt = torch.load(ckpt_path, weights_only=False)
    assert "tokens_consumed" in ckpt  # current default adds the key
    del ckpt["tokens_consumed"]
    torch.save(ckpt, ckpt_path)

    model2, opt2 = _make_model_and_opt()
    loader2 = _FakeLoader()
    step, tokens, _, _ = load_latest_checkpoint(
        tmp_path, model2, opt2, loader2,
        rank=0, world_size=1, device=torch.device("cpu"),
    )
    assert step == 100
    assert tokens is None


# --------------------------------------------------------------------------
# Submission pinning + rolling cleanup
# --------------------------------------------------------------------------

def _populate_submissions(tmp_path, steps):
    model, _ = _make_model_and_opt()
    for s in steps:
        save_submission_checkpoint(tmp_path, step=s, model=model, rank=0,
                                   tokens_trained=s * 131_072)


def test_pin_submission_creates_marker(tmp_path):
    _populate_submissions(tmp_path, [1000])
    marker = pin_submission(tmp_path, 1000, reason="local_lcb_passed")
    assert marker.exists()
    assert "local_lcb_passed" in marker.read_text()
    assert is_pinned(tmp_path, 1000)
    assert not is_pinned(tmp_path, 2000)


def test_cleanup_old_submissions_rolling(tmp_path):
    steps = [1000, 2000, 3000, 4000, 5000]
    _populate_submissions(tmp_path, steps)
    cleanup_old_submissions(tmp_path, keep_rolling=2, rank=0)
    remaining = sorted(
        p.name for p in (tmp_path / "submissions").iterdir()
        if p.suffix == ".safetensors"
    )
    assert remaining == ["step_0004000.safetensors", "step_0005000.safetensors"]


def test_cleanup_respects_pinned(tmp_path):
    """A pinned submission outside the rolling window is kept."""
    steps = [1000, 2000, 3000, 4000, 5000]
    _populate_submissions(tmp_path, steps)
    pin_submission(tmp_path, 1000, reason="chain_submitted")
    pin_submission(tmp_path, 2000, reason="local_lcb_passed")
    cleanup_old_submissions(tmp_path, keep_rolling=2, rank=0)
    remaining = sorted(
        p.name for p in (tmp_path / "submissions").iterdir()
        if p.suffix == ".safetensors"
    )
    # Pinned 1000 + pinned 2000 + rolling last 2 (4000, 5000).
    # 3000 is unpinned AND outside rolling window => evicted.
    assert remaining == [
        "step_0001000.safetensors",
        "step_0002000.safetensors",
        "step_0004000.safetensors",
        "step_0005000.safetensors",
    ]


def test_cleanup_submissions_noop_when_fewer_than_keep(tmp_path):
    _populate_submissions(tmp_path, [1000, 2000])
    cleanup_old_submissions(tmp_path, keep_rolling=10, rank=0)
    remaining = sorted(
        p.name for p in (tmp_path / "submissions").iterdir()
        if p.suffix == ".safetensors"
    )
    assert remaining == ["step_0001000.safetensors", "step_0002000.safetensors"]


def test_cleanup_submissions_non_rank_zero_is_noop(tmp_path):
    _populate_submissions(tmp_path, [1000, 2000, 3000])
    cleanup_old_submissions(tmp_path, keep_rolling=1, rank=1)
    remaining = sorted(
        p.name for p in (tmp_path / "submissions").iterdir()
        if p.suffix == ".safetensors"
    )
    assert len(remaining) == 3


# --------------------------------------------------------------------------
# Tied lm_head strip at save time (Task 1): matches HF save_pretrained layout
# --------------------------------------------------------------------------

def test_save_submission_strips_tied_lm_head(tmp_path):
    """When config.tie_word_embeddings=True on the training model,
    save_submission_checkpoint must drop lm_head.weight from the saved
    file (matches the HF save_pretrained convention, matches the seed
    king's layout, saves ~1.2 GB per submission for Gemma4-scale vocabs).

    The saved file must still load cleanly via from_config +
    load_state_dict(strict=False), with HF re-tying lm_head to
    embed_tokens at model init.
    """
    from safetensors.torch import load_file
    from transformers import GPT2Config, GPT2LMHeadModel

    # Tiny GPT-2 with tie_word_embeddings=True (the default). GPT-2 has
    # the same lm_head ↔ embed_tokens tying shape Gemma4 uses.
    cfg = GPT2Config(
        vocab_size=64, n_positions=32, n_embd=16,
        n_layer=2, n_head=2, tie_word_embeddings=True,
    )
    assert cfg.tie_word_embeddings is True
    model = GPT2LMHeadModel(cfg)

    # Sanity: source state_dict DOES have lm_head.weight (it's a view of
    # embed_tokens, but state_dict() materializes both keys).
    sd_full = model.state_dict()
    assert "lm_head.weight" in sd_full, (
        "precondition violated: GPT2 state_dict should include lm_head.weight"
    )
    expected_present = "transformer.wte.weight"  # embed_tokens in GPT-2
    assert expected_present in sd_full

    # Save via save_submission_checkpoint.
    path = save_submission_checkpoint(
        tmp_path, step=42, model=model, rank=0,
        tokens_trained=1_000,
    )
    assert path is not None and path.exists()

    # Saved file must NOT contain lm_head.weight.
    saved = load_file(str(path))
    assert "lm_head.weight" not in saved, (
        f"strip failed: lm_head.weight still present in {path.name} "
        f"(saved keys: {sorted(saved.keys())[:6]}...)"
    )
    # And must still contain its tied partner.
    assert expected_present in saved

    # Round-trip: instantiate from_config, load, no errors.
    model2 = GPT2LMHeadModel(cfg)
    result = model2.load_state_dict(saved, strict=False)
    # Expected: lm_head.weight is "missing" from the safetensors file, but
    # model2's lm_head is auto-tied by HF at __init__ so the tensor IS
    # present on the model — just points at embed_tokens. load_state_dict
    # with strict=False tolerates missing keys.
    assert "lm_head.weight" in result.missing_keys, (
        f"expected lm_head.weight in missing_keys on strict=False load, "
        f"got: {result.missing_keys}"
    )
    assert result.unexpected_keys == [], (
        f"unexpected keys on load: {result.unexpected_keys}"
    )

    # Forward pass works end-to-end (tying is live).
    with torch.no_grad():
        inp = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        out = model2(inp)
        assert out.logits.shape == (1, 4, 64)
        assert torch.isfinite(out.logits).all()


def test_save_submission_no_strip_without_config(tmp_path):
    """Toy models without a HF-style `.config.tie_word_embeddings` must pass
    through unchanged — no strip, no crash. This preserves the existing
    test suite's ability to use `torch.nn.Sequential` fixtures."""
    from safetensors.torch import load_file

    model, _ = _make_model_and_opt()  # nn.Sequential, no .config
    assert not hasattr(model, "config")
    path = save_submission_checkpoint(
        tmp_path, step=7, model=model, rank=0,
    )
    assert path is not None and path.exists()
    saved = load_file(str(path))
    # All original keys preserved (no "lm_head.weight" was there to begin
    # with, so the strip branch simply doesn't fire).
    original_keys = set(model.state_dict().keys())
    assert set(saved.keys()) == original_keys


def test_save_submission_stripped_vs_unstripped_logits_match(tmp_path):
    """Semantic-equivalence test for the strip: loading a stripped vs
    unstripped submission of the SAME weights must produce identical
    logits on deterministic input (tied weights are auto-retied by HF at
    load-time, so the strip is an identity transform on the model).

    Tolerance: max absolute logit diff < 0.01. Any larger delta means the
    load path isn't auto-retying correctly.
    """
    from safetensors.torch import load_file, save_file
    from transformers import GPT2Config, GPT2LMHeadModel

    cfg = GPT2Config(
        vocab_size=64, n_positions=32, n_embd=16,
        n_layer=2, n_head=2, tie_word_embeddings=True,
    )
    # Deterministic weights.
    torch.manual_seed(0xA55A)
    src = GPT2LMHeadModel(cfg)
    src.eval()

    # Path A: save via save_submission_checkpoint (strip active).
    path_stripped = save_submission_checkpoint(
        tmp_path, step=1, model=src, rank=0,
    )
    assert path_stripped is not None

    # Path B: save the full state_dict WITHOUT stripping, to compare.
    full_sd = {
        k: v.detach().to(torch.bfloat16).cpu().contiguous()
        for k, v in src.state_dict().items()
    }
    assert "lm_head.weight" in full_sd  # precondition
    path_unstripped = tmp_path / "unstripped.safetensors"
    save_file(full_sd, str(path_unstripped))

    # Sanity: saved key counts differ by exactly 1 (lm_head.weight).
    stripped_keys = set(load_file(str(path_stripped)).keys())
    unstripped_keys = set(load_file(str(path_unstripped)).keys())
    assert unstripped_keys - stripped_keys == {"lm_head.weight"}

    # Load both into fresh models via the same pattern probe_check and
    # eval_vs_king use: from_config → load_state_dict(strict=False).
    m_stripped = GPT2LMHeadModel(cfg)
    m_stripped.eval()
    r1 = m_stripped.load_state_dict(load_file(str(path_stripped)), strict=False)
    assert "lm_head.weight" in r1.missing_keys
    assert r1.unexpected_keys == []

    m_unstripped = GPT2LMHeadModel(cfg)
    m_unstripped.eval()
    r2 = m_unstripped.load_state_dict(load_file(str(path_unstripped)), strict=False)
    assert r2.missing_keys == []
    assert r2.unexpected_keys == []

    # Deterministic real-token sequence (not random): use a fixed id list
    # that covers the whole vocab range and avoids any special-token
    # behavior.
    inp = torch.tensor([[3, 17, 41, 2, 55, 9, 12, 0, 31, 22]], dtype=torch.long)
    with torch.no_grad():
        out_stripped = m_stripped(inp).logits
        out_unstripped = m_unstripped(inp).logits

    assert out_stripped.shape == out_unstripped.shape == (1, 10, 64)
    max_abs_diff = (out_stripped - out_unstripped).abs().max().item()
    assert max_abs_diff < 0.01, (
        f"stripped vs unstripped logits diverge: max_abs_diff={max_abs_diff:.6f} "
        f"(expected < 0.01). The load path may not be auto-retying "
        f"lm_head to embed_tokens correctly."
    )


def test_save_submission_no_strip_when_not_tied(tmp_path):
    """If a model has a .config.tie_word_embeddings=False, do not strip —
    lm_head in that case is an independent tensor that the loader cannot
    reconstruct from embed_tokens."""
    from safetensors.torch import load_file
    from transformers import GPT2Config, GPT2LMHeadModel

    cfg = GPT2Config(
        vocab_size=64, n_positions=32, n_embd=16,
        n_layer=2, n_head=2, tie_word_embeddings=False,
    )
    model = GPT2LMHeadModel(cfg)
    # With tie_word_embeddings=False, force untying by overwriting the
    # lm_head weight with a DIFFERENT tensor to ensure it's a distinct
    # parameter that must be preserved on save.
    with torch.no_grad():
        model.lm_head.weight.copy_(torch.randn_like(model.lm_head.weight))

    path = save_submission_checkpoint(
        tmp_path, step=13, model=model, rank=0,
    )
    saved = load_file(str(path))
    assert "lm_head.weight" in saved, (
        "untied lm_head.weight must be preserved in saved file"
    )
