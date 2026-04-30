"""Tests for schedule.py (cooldown_mode follow-up to Step 16e).

Required cases per relay:
  - test_cooldown_auto_mode_triggers_at_total_minus_cooldown_tokens
  - test_cooldown_manual_mode_does_not_trigger_automatically
  - test_cooldown_manual_mode_triggers_on_request_signal
  - test_cooldown_manual_mode_after_total_tokens_continues_until_signal

Plus supporting cases for warmup ramp, validation, and isolation.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

_TEUTONIC = Path(__file__).resolve().parent.parent
if str(_TEUTONIC) not in sys.path:
    sys.path.insert(0, str(_TEUTONIC))

import schedule as schedule_mod
from schedule import (
    REQUEST_COOLDOWN_SIGNAL,
    CooldownMode,
    WSDConfig,
    WSDState,
    compute_lr,
    in_cooldown,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cfg(mode=CooldownMode.AUTO, signal_dir=None, **overrides):
    base = dict(
        peak_lr=5.0e-5,
        min_lr=5.0e-6,
        warmup_tokens=500_000_000,
        cooldown_tokens=2_000_000_000,
        total_tokens=50_000_000_000,
        cooldown_mode=mode,
        signal_dir=signal_dir,
    )
    base.update(overrides)
    return WSDConfig(**base)


# ---------------------------------------------------------------------------
# Warmup + stable phase (mode-agnostic)
# ---------------------------------------------------------------------------

def test_warmup_ramps_linearly_from_zero_to_peak():
    cfg = _cfg()
    s = WSDState()
    assert compute_lr(cfg, s, 0) == pytest.approx(0.0)
    assert compute_lr(cfg, s, 250_000_000) == pytest.approx(2.5e-5)
    assert compute_lr(cfg, s, 500_000_000) == pytest.approx(5.0e-5)
    # Past warmup -> stable (auto mode hasn't reached cooldown_start).
    assert compute_lr(cfg, s, 1_000_000_000) == pytest.approx(5.0e-5)
    assert in_cooldown(s) is False


# ---------------------------------------------------------------------------
# REQUIRED: auto-mode cooldown trigger
# ---------------------------------------------------------------------------

def test_cooldown_auto_mode_triggers_at_total_minus_cooldown_tokens():
    """Auto mode: cooldown begins at total_tokens - cooldown_tokens.
    With defaults (50B - 2B = 48B), the LR is at peak just before 48B
    and starts decaying at 48B."""
    cfg = _cfg(mode=CooldownMode.AUTO)
    s = WSDState()
    # Just before cooldown -> stable.
    assert compute_lr(cfg, s, 47_999_999_999) == pytest.approx(5.0e-5)
    assert in_cooldown(s) is False
    # At cooldown start.
    assert compute_lr(cfg, s, 48_000_000_000) == pytest.approx(5.0e-5)
    assert in_cooldown(s) is True
    assert s.cooldown_triggered_by == "auto"
    # Halfway through cooldown ramp (49B): peak/min midpoint.
    midpoint = 0.5 * (5.0e-5 + 5.0e-6)
    assert compute_lr(cfg, s, 49_000_000_000) == pytest.approx(midpoint, rel=1e-6)
    # End of cooldown.
    assert compute_lr(cfg, s, 50_000_000_000) == pytest.approx(5.0e-6)
    # Past total: clamped at min_lr.
    assert compute_lr(cfg, s, 60_000_000_000) == pytest.approx(5.0e-6)


def test_auto_mode_latch_is_sticky():
    """Once auto cooldown latches, the start point is fixed even if
    tokens_consumed somehow goes backwards (defensive)."""
    cfg = _cfg(mode=CooldownMode.AUTO)
    s = WSDState()
    compute_lr(cfg, s, 48_500_000_000)
    assert s.cooldown_started_at_tokens == 48_000_000_000
    # Subsequent calls keep the same start.
    compute_lr(cfg, s, 49_000_000_000)
    assert s.cooldown_started_at_tokens == 48_000_000_000


# ---------------------------------------------------------------------------
# REQUIRED: manual mode does not auto-trigger
# ---------------------------------------------------------------------------

def test_cooldown_manual_mode_does_not_trigger_automatically(tmp_path):
    """Manual mode + no signal: stays at peak_lr forever, even past
    total_tokens. The relay's "extend the run" use case."""
    sig = tmp_path / "signals"; sig.mkdir()
    cfg = _cfg(mode=CooldownMode.MANUAL, signal_dir=sig)
    s = WSDState()
    for tokens in (1_000_000_000, 25_000_000_000, 48_000_000_000,
                   50_000_000_000, 60_000_000_000):
        assert compute_lr(cfg, s, tokens) == pytest.approx(5.0e-5), tokens
    assert in_cooldown(s) is False


def test_cooldown_manual_mode_no_signal_dir_never_triggers():
    """signal_dir=None in manual mode is a degenerate config — the run
    can never enter cooldown. compute_lr stays at peak indefinitely."""
    cfg = _cfg(mode=CooldownMode.MANUAL, signal_dir=None)
    s = WSDState()
    assert compute_lr(cfg, s, 100_000_000_000) == pytest.approx(5.0e-5)
    assert in_cooldown(s) is False


# ---------------------------------------------------------------------------
# REQUIRED: manual mode triggers on signal
# ---------------------------------------------------------------------------

def test_cooldown_manual_mode_triggers_on_request_signal(tmp_path):
    """Manual mode + REQUEST_COOLDOWN signal: cooldown ramp anchored
    at the current token count, regardless of total_tokens."""
    sig = tmp_path / "signals"; sig.mkdir()
    cfg = _cfg(mode=CooldownMode.MANUAL, signal_dir=sig)
    s = WSDState()

    # Pre-signal: stable.
    assert compute_lr(cfg, s, 30_000_000_000) == pytest.approx(5.0e-5)
    assert in_cooldown(s) is False

    # Operator drops the signal.
    (sig / REQUEST_COOLDOWN_SIGNAL).write_text("now")

    # Next call latches the cooldown anchor at tokens_consumed=35B.
    assert compute_lr(cfg, s, 35_000_000_000) == pytest.approx(5.0e-5)
    assert in_cooldown(s) is True
    assert s.cooldown_started_at_tokens == 35_000_000_000
    assert s.cooldown_triggered_by == "manual_signal"

    # Halfway through the 2B ramp (i.e. at 36B): midpoint.
    midpoint = 0.5 * (5.0e-5 + 5.0e-6)
    assert compute_lr(cfg, s, 36_000_000_000) == pytest.approx(midpoint, rel=1e-6)

    # End of ramp (37B): min_lr.
    assert compute_lr(cfg, s, 37_000_000_000) == pytest.approx(5.0e-6)


def test_cooldown_manual_signal_removed_after_latch_does_not_cancel(tmp_path):
    """Once the latch fires, removing the signal file does not cancel
    cooldown. Avoids LR-jitter from a flapping file."""
    sig = tmp_path / "signals"; sig.mkdir()
    sig_file = sig / REQUEST_COOLDOWN_SIGNAL
    cfg = _cfg(mode=CooldownMode.MANUAL, signal_dir=sig)
    s = WSDState()

    sig_file.write_text("go")
    compute_lr(cfg, s, 30_000_000_000)
    assert in_cooldown(s) is True

    # Operator removes the signal — should have no effect on cooldown.
    sig_file.unlink()
    midpoint = 0.5 * (5.0e-5 + 5.0e-6)
    assert compute_lr(cfg, s, 31_000_000_000) == pytest.approx(midpoint, rel=1e-6)


def test_cooldown_manual_signal_during_warmup_anchors_at_warmup_end(tmp_path):
    """Defensive: if the signal arrives during warmup, the cooldown
    anchor is bounded below by warmup_tokens so we don't briefly
    decay before warmup completes."""
    sig = tmp_path / "signals"; sig.mkdir()
    (sig / REQUEST_COOLDOWN_SIGNAL).write_text("early")
    cfg = _cfg(mode=CooldownMode.MANUAL, signal_dir=sig,
               warmup_tokens=500_000_000)
    s = WSDState()

    # During warmup at 100M tokens — warmup ramp still applies.
    lr_warm = compute_lr(cfg, s, 100_000_000)
    assert lr_warm == pytest.approx(5.0e-5 * 100_000_000 / 500_000_000, rel=1e-6)
    assert in_cooldown(s) is False  # warmup branch bypasses resolver

    # Past warmup: anchor bounded at warmup_tokens, not the lower
    # tokens_consumed=100M.
    compute_lr(cfg, s, 600_000_000)
    assert s.cooldown_started_at_tokens == 600_000_000
    assert s.cooldown_started_at_tokens >= cfg.warmup_tokens


# ---------------------------------------------------------------------------
# REQUIRED: manual mode after total_tokens continues until signal
# ---------------------------------------------------------------------------

def test_cooldown_manual_mode_after_total_tokens_continues_until_signal(tmp_path):
    """Manual mode key feature: if no signal arrives, the run can
    extend past total_tokens at peak_lr. When the operator finally
    drops the signal at e.g. 60B, the ramp anchors there."""
    sig = tmp_path / "signals"; sig.mkdir()
    cfg = _cfg(mode=CooldownMode.MANUAL, signal_dir=sig)
    s = WSDState()

    # Past total_tokens with no signal -> still peak_lr.
    assert compute_lr(cfg, s, 50_000_000_000) == pytest.approx(5.0e-5)
    assert compute_lr(cfg, s, 55_000_000_000) == pytest.approx(5.0e-5)
    assert compute_lr(cfg, s, 60_000_000_000) == pytest.approx(5.0e-5)
    assert in_cooldown(s) is False

    # Operator drops signal at 60B.
    (sig / REQUEST_COOLDOWN_SIGNAL).write_text("ok")

    # Cooldown anchored at 60B, ramp continues for cooldown_tokens
    # past that (i.e. ramp end at 62B).
    assert compute_lr(cfg, s, 60_000_000_000) == pytest.approx(5.0e-5)
    assert s.cooldown_started_at_tokens == 60_000_000_000
    midpoint = 0.5 * (5.0e-5 + 5.0e-6)
    assert compute_lr(cfg, s, 61_000_000_000) == pytest.approx(midpoint, rel=1e-6)
    assert compute_lr(cfg, s, 62_000_000_000) == pytest.approx(5.0e-6)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def test_invalid_warmup_geq_total_rejected():
    with pytest.raises(ValueError, match="warmup_tokens"):
        _cfg(warmup_tokens=60_000_000_000)


def test_invalid_negative_tokens_rejected():
    with pytest.raises(ValueError):
        _cfg(warmup_tokens=-1)


def test_invalid_min_lr_above_peak_rejected():
    with pytest.raises(ValueError, match="min_lr"):
        _cfg(min_lr=1.0)


def test_compute_lr_negative_tokens_rejected():
    cfg = _cfg()
    s = WSDState()
    with pytest.raises(ValueError, match="tokens_consumed"):
        compute_lr(cfg, s, -1)


# ---------------------------------------------------------------------------
# Config integration: yaml has the new keys with sensible defaults
# ---------------------------------------------------------------------------

def test_run_template_yaml_has_cooldown_mode():
    import yaml
    repo_root = Path(__file__).resolve().parent.parent
    cfg_text = (repo_root / "configs" / "run_template.yaml").read_text()
    cfg = yaml.safe_load(cfg_text)
    sched = cfg["schedule"]
    assert sched["cooldown_mode"] == "auto", (
        "default mode must be auto — preserves prior run behavior"
    )
    assert "signal_dir" in sched


# ---------------------------------------------------------------------------
# Inert isolation
# ---------------------------------------------------------------------------

def test_no_train_v1_import():
    src = Path(schedule_mod.__file__).read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "train_v1" not in alias.name
        if isinstance(node, ast.ImportFrom):
            assert node.module is None or "train_v1" not in node.module
    assert not hasattr(schedule_mod, "train_v1")


def test_no_gate_keys_exposure():
    src = Path(schedule_mod.__file__).read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert node.id != "GATE_KEYS"
            assert node.id != "ARCH_INVARIANTS"
        if isinstance(node, ast.Attribute):
            assert node.attr != "GATE_KEYS"
            assert node.attr != "ARCH_INVARIANTS"
    assert not hasattr(schedule_mod, "GATE_KEYS")
    assert not hasattr(schedule_mod, "ARCH_INVARIANTS")
