"""Tests for eval_candidate.py (operator-driven candidate eval CLI)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_TEUTONIC = Path(__file__).resolve().parent.parent
if str(_TEUTONIC) not in sys.path:
    sys.path.insert(0, str(_TEUTONIC))

import eval_candidate
from eval_candidate import (
    LOCKED_EVAL_N,
    MARGINAL_THRESHOLD,
    SUBMIT_THRESHOLD,
    VALIDATOR_DELTA,
    build_seed_str,
    recommendation,
    run_candidate_eval,
    select_held_out_shard,
)


# ---------------------------------------------------------------------------
# Seed-str shape
# ---------------------------------------------------------------------------

def test_eval_candidate_seed_str_validator_match(tmp_path):
    """When --block-hash + --hotkey provided, seed_str matches eval_server's
    construction byte-for-byte (eval_server.py:407 seed_str =
    f"{block_hash}:{hotkey}")."""
    seed_str, mode = build_seed_str(
        block_hash="0xabc123",
        hotkey="5HgDyvFUXW3NS46dQ45HiJvE3YUGPJt483xCy57qSCD9WZRa",
        candidate_path=tmp_path / "step_001.safetensors",
        king_repo="iris-999/Teutonic-VIII-5GCPdbk3-vXYZ",
    )
    assert mode == "validator_match"
    assert seed_str == "0xabc123:5HgDyvFUXW3NS46dQ45HiJvE3YUGPJt483xCy57qSCD9WZRa"


def test_eval_candidate_seed_str_preflight_when_block_hash_missing(tmp_path):
    """No block_hash -> preflight mode with deterministic seed."""
    seed_str, mode = build_seed_str(
        block_hash=None, hotkey="5HgD...",
        candidate_path=tmp_path / "step_001.safetensors",
        king_repo="iris-999/Teutonic-VIII-5GCPdbk3-vXYZ",
    )
    assert mode == "preflight"
    assert seed_str.startswith("preflight:")
    assert "step_001.safetensors" in seed_str
    assert "iris-999/Teutonic-VIII-5GCPdbk3-vXYZ" in seed_str


def test_eval_candidate_seed_str_preflight_when_hotkey_missing(tmp_path):
    seed_str, mode = build_seed_str(
        block_hash="0xabc123", hotkey=None,
        candidate_path=tmp_path / "step_001.safetensors",
        king_repo="r/k",
    )
    assert mode == "preflight"


def test_eval_candidate_preflight_seed_is_deterministic(tmp_path):
    """Same args -> same preflight seed."""
    args = dict(
        block_hash=None, hotkey=None,
        candidate_path=tmp_path / "step_001.safetensors",
        king_repo="r/k", preflight_tag="preflight",
    )
    s1, _ = build_seed_str(**args)
    s2, _ = build_seed_str(**args)
    assert s1 == s2


def test_eval_candidate_preflight_tag_changes_seed(tmp_path):
    """Different --preflight-tag values let operator bound variance by
    running multiple preflight evals."""
    args = dict(
        block_hash=None, hotkey=None,
        candidate_path=tmp_path / "step_001.safetensors",
        king_repo="r/k",
    )
    s1, _ = build_seed_str(preflight_tag="run1", **args)
    s2, _ = build_seed_str(preflight_tag="run2", **args)
    assert s1 != s2


# ---------------------------------------------------------------------------
# Recommendation logic
# ---------------------------------------------------------------------------

def test_eval_candidate_recommendation_band():
    assert recommendation(0.020) == "SUBMIT"
    assert recommendation(SUBMIT_THRESHOLD) == "SUBMIT"  # exactly at 0.015
    assert recommendation(0.0149) == "MARGINAL"
    assert recommendation(MARGINAL_THRESHOLD) == "MARGINAL"  # exactly at 0.012
    assert recommendation(0.0119) == "DEFER"
    assert recommendation(0.0) == "DEFER"
    assert recommendation(-0.05) == "DEFER"


# ---------------------------------------------------------------------------
# Held-out shard selection
# ---------------------------------------------------------------------------

def _write_eval_shards(tmp_path, eval_ids, diag_ids=()):
    p = tmp_path / "eval_shards.json"
    p.write_text(json.dumps({
        "eval_shard_ids": list(eval_ids),
        "diagnostic_shard_ids": list(diag_ids),
    }))
    return p


def _fake_manifest(shard_ids):
    """Build a minimal manifest matching shard_loader.fetch_manifest output
    shape: {'shards': [{'key': 'dataset/v2/shards/shard_NNNNNN.npy', ...}, ...]}"""
    return {
        "version": "v2",
        "total_shards": len(shard_ids),
        "shards": [
            {"key": f"dataset/v2/shards/shard_{sid:06d}.npy",
             "n_tokens": 536_870_912, "size_bytes": 1_000_000,
             "sha256": "x" * 64}
            for sid in shard_ids
        ],
    }


def test_select_held_out_shard_picks_from_held_out_only(tmp_path):
    """Selected shard must come from eval_shards.json's exclusion list,
    not from the full manifest."""
    eval_cfg = _write_eval_shards(tmp_path, [47, 89, 189, 421, 712])
    manifest = _fake_manifest([0, 47, 89, 189, 421, 712, 1000])
    pick = select_held_out_shard("test:seed", eval_cfg, manifest)
    # Pick must be one of the held-out IDs.
    assert pick in {
        "dataset/v2/shards/shard_000047.npy",
        "dataset/v2/shards/shard_000089.npy",
        "dataset/v2/shards/shard_000189.npy",
        "dataset/v2/shards/shard_000421.npy",
        "dataset/v2/shards/shard_000712.npy",
    }


def test_select_held_out_shard_deterministic_on_seed(tmp_path):
    eval_cfg = _write_eval_shards(tmp_path, [47, 89, 189, 421, 712])
    manifest = _fake_manifest([47, 89, 189, 421, 712])
    p1 = select_held_out_shard("seed1", eval_cfg, manifest)
    p2 = select_held_out_shard("seed1", eval_cfg, manifest)
    assert p1 == p2


def test_select_held_out_shard_raises_when_empty(tmp_path):
    eval_cfg = _write_eval_shards(tmp_path, [])
    manifest = _fake_manifest([0, 1, 2])
    with pytest.raises(RuntimeError, match="no held-out"):
        select_held_out_shard("seed", eval_cfg, manifest)


# ---------------------------------------------------------------------------
# End-to-end with mocked eval runner
# ---------------------------------------------------------------------------

def _mock_eval_runner_factory(mu_hat: float, lcb: float, n: int = LOCKED_EVAL_N):
    def _runner(*, king_repo, challenger_path, shard_key, seed_str, num_windows, num_gpus):
        return {"mu_hat": mu_hat, "lcb": lcb, "n_samples": n}
    return _runner


def _stage_minimal_candidate(tmp_path):
    """Build a fake candidate dir (already HF-loadable so stage_candidate_for_eval
    returns it as-is). Avoids needing real .safetensors / king config download."""
    d = tmp_path / "candidate"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({
        "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
        "vocab_size": 262144, "tie_word_embeddings": True,
    }))
    (d / "model.safetensors").write_text("placeholder")
    return d


def test_eval_candidate_above_threshold_recommends_submit(tmp_path):
    cand = _stage_minimal_candidate(tmp_path)
    eval_cfg = _write_eval_shards(tmp_path, [47, 89])
    manifest = _fake_manifest([47, 89])
    out = run_candidate_eval(
        candidate_ckpt=cand,
        king_repo="iris-999/Teutonic-VIII-5GCPdbk3-vXYZ",
        eval_shards_config=eval_cfg,
        num_windows=LOCKED_EVAL_N,
        num_gpus=4,
        block_hash=None, hotkey=None,
        preflight_tag="preflight",
        stage_root=tmp_path / "stage",
        eval_runner=_mock_eval_runner_factory(mu_hat=0.040, lcb=0.022),
        manifest_loader=lambda: manifest,
    )
    assert out["recommendation"] == "SUBMIT"
    assert out["lcb"] == pytest.approx(0.022)
    assert out["mu_hat"] == pytest.approx(0.040)
    assert out["seed_mode"] == "preflight"
    assert out["n_samples"] == LOCKED_EVAL_N


def test_eval_candidate_below_threshold_recommends_defer(tmp_path):
    cand = _stage_minimal_candidate(tmp_path)
    eval_cfg = _write_eval_shards(tmp_path, [47])
    manifest = _fake_manifest([47])
    out = run_candidate_eval(
        candidate_ckpt=cand, king_repo="r/k",
        eval_shards_config=eval_cfg,
        num_windows=LOCKED_EVAL_N, num_gpus=4,
        block_hash=None, hotkey=None,
        preflight_tag="preflight",
        stage_root=tmp_path / "stage",
        eval_runner=_mock_eval_runner_factory(mu_hat=0.005, lcb=0.003),
        manifest_loader=lambda: manifest,
    )
    assert out["recommendation"] == "DEFER"


def test_eval_candidate_marginal_band_recommends_marginal(tmp_path):
    cand = _stage_minimal_candidate(tmp_path)
    eval_cfg = _write_eval_shards(tmp_path, [47])
    manifest = _fake_manifest([47])
    out = run_candidate_eval(
        candidate_ckpt=cand, king_repo="r/k",
        eval_shards_config=eval_cfg,
        num_windows=LOCKED_EVAL_N, num_gpus=4,
        block_hash=None, hotkey=None,
        preflight_tag="preflight",
        stage_root=tmp_path / "stage",
        eval_runner=_mock_eval_runner_factory(mu_hat=0.020, lcb=0.0135),
        manifest_loader=lambda: manifest,
    )
    assert out["recommendation"] == "MARGINAL"


def test_eval_candidate_validator_match_seed_when_block_hash_provided(tmp_path):
    """End-to-end with --block-hash + --hotkey: seed_mode=validator_match,
    seed_str matches eval_server.py:407 shape."""
    cand = _stage_minimal_candidate(tmp_path)
    eval_cfg = _write_eval_shards(tmp_path, [47])
    manifest = _fake_manifest([47])
    captured_seed = []
    def _capture_runner(**kw):
        captured_seed.append(kw["seed_str"])
        return {"mu_hat": 0.025, "lcb": 0.018, "n_samples": LOCKED_EVAL_N}
    out = run_candidate_eval(
        candidate_ckpt=cand,
        king_repo="r/k",
        eval_shards_config=eval_cfg,
        num_windows=LOCKED_EVAL_N, num_gpus=4,
        block_hash="0xabc123",
        hotkey="5HgDyvFUXW3NS46dQ45HiJvE3YUGPJt483xCy57qSCD9WZRa",
        preflight_tag="preflight",
        stage_root=tmp_path / "stage",
        eval_runner=_capture_runner,
        manifest_loader=lambda: manifest,
    )
    assert out["seed_mode"] == "validator_match"
    assert captured_seed[0] == "0xabc123:5HgDyvFUXW3NS46dQ45HiJvE3YUGPJt483xCy57qSCD9WZRa"


# ---------------------------------------------------------------------------
# Inert isolation
# ---------------------------------------------------------------------------

def test_eval_candidate_no_train_v1_import():
    import ast as _ast
    src = Path(eval_candidate.__file__).read_text()
    tree = _ast.parse(src)
    for node in _ast.walk(tree):
        if isinstance(node, _ast.Import):
            for alias in node.names:
                assert "train_v1" not in alias.name
        if isinstance(node, _ast.ImportFrom):
            assert node.module is None or "train_v1" not in node.module
    # Loading eval_candidate must not have pulled train_v1.
    assert "train_v1" not in sys.modules


def test_eval_candidate_locked_constants_match_validator():
    """Sanity: the constants we pin against must be the validator-locked
    values per the upstream protocol audit."""
    assert LOCKED_EVAL_N == 10_000   # validator.py:41 EVAL_N
    assert SUBMIT_THRESHOLD == 0.015 # our buffer above 0.01
    assert VALIDATOR_DELTA == 0.01   # validator's online cutoff
