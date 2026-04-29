"""Validator gate-match assertion tests.

Verifies that train_v1.assert_validator_gate_match raises on any of the
8 validator gate keys diverging between our config and king's config.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

# Add repo root to sys.path so `import train_v1` works when tests are run
# from a different cwd (matches the pattern used in other test_submit_*.py).
_TEUTONIC = Path(__file__).resolve().parent.parent
if str(_TEUTONIC) not in sys.path:
    sys.path.insert(0, str(_TEUTONIC))

from train_v1 import GATE_KEYS, assert_validator_gate_match  # noqa: E402


def _make_cfg(**overrides):
    """Build a SimpleNamespace with all 8 gate keys at known-good
    Teutonic-VIII values (verified against unconst/Teutonic-VIII)."""
    base = dict(
        vocab_size=262144,
        hidden_size=4096,
        num_hidden_layers=36,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=12288,
        model_type="qwen3",
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_gate_match_passes_on_identical_configs():
    cfg = _make_cfg()
    # No raise expected.
    assert_validator_gate_match(cfg, cfg, rank=0)


def test_gate_match_fails_on_vocab_mismatch():
    """Catches the Qwen3-native-vocab vs Gemma-3-tokenizer-vocab confusion:
    if we accidentally load a 151,936-vocab Qwen3 base instead of king's
    262,144-vocab variant, gate-match must fail."""
    ours = _make_cfg(vocab_size=151936)
    king = _make_cfg(vocab_size=262144)
    with pytest.raises(RuntimeError, match="validator gate-match failed"):
        assert_validator_gate_match(ours, king, rank=0)


def test_gate_match_fails_on_hidden_size_mismatch():
    ours = _make_cfg(hidden_size=2048)
    king = _make_cfg(hidden_size=4096)
    with pytest.raises(RuntimeError, match="validator gate-match failed"):
        assert_validator_gate_match(ours, king, rank=0)


def test_gate_match_fails_on_model_type_mismatch():
    """Catches the cross-family confusion: Gemma4 weights loaded into a
    Qwen3 king's slot would not survive validator load."""
    ours = _make_cfg(model_type="gemma4_text")
    king = _make_cfg(model_type="qwen3")
    with pytest.raises(RuntimeError, match="validator gate-match failed"):
        assert_validator_gate_match(ours, king, rank=0)


def test_gate_match_reports_all_mismatches():
    """When multiple keys diverge, the error message names the count
    explicitly so the operator knows the scope of the problem."""
    ours = _make_cfg(vocab_size=151936, hidden_size=2048, num_hidden_layers=24)
    king = _make_cfg()
    with pytest.raises(RuntimeError) as exc_info:
        assert_validator_gate_match(ours, king, rank=0)
    assert "3 key" in str(exc_info.value)


def test_gate_keys_count_is_eight():
    """Sanity: validator gate is exactly 8 keys; if this changes, the
    docstring + commit message + BRANCH_STATE.md note must be updated."""
    assert len(GATE_KEYS) == 8
