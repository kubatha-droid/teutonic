"""Tests for operator_gates.py (first-submit gate, follow-up to 16e).

Required cases per relay:
  - test_first_submit_gate_blocks_when_signal_present
  - test_first_submit_gate_passthrough_when_signal_absent
  - test_first_submit_gate_only_fires_once_per_run
  - test_first_submit_reject_signal_routes_to_terminal_error
  - test_first_submit_gate_state_persisted_across_restart

Plus supporting cases for poll-loop behavior, signal precedence, and
isolation discipline.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

_TEUTONIC = Path(__file__).resolve().parent.parent
if str(_TEUTONIC) not in sys.path:
    sys.path.insert(0, str(_TEUTONIC))

import operator_gates
from operator_gates import (
    APPROVE_FIRST_SUBMIT,
    DEFAULT_POLL_INTERVAL_SEC,
    FirstSubmitGateOutcome,
    PAUSE_BEFORE_FIRST_SUBMIT,
    REJECT_FIRST_SUBMIT,
    check_first_submit_gate,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _coordinator_at_submission_pending():
    """Drive the coordinator IDLE -> TRAINING -> EVAL_PENDING ->
    EVAL_RUNNING -> SUBMISSION_PENDING. The exact route is verified
    against the FSM table elsewhere; here we only need to land in the
    state where the gate fires."""
    from coordinator import Coordinator, Event, State
    c = Coordinator()
    c.dispatch(Event.INITIALIZED)              # IDLE -> TRAINING
    c.dispatch(Event.EVAL_TRIGGER_FIRED)       # TRAINING -> EVAL_PENDING
    c.dispatch(Event.EVAL_STARTED)             # EVAL_PENDING -> EVAL_RUNNING
    c.dispatch(Event.EVAL_PASSED)              # EVAL_RUNNING -> SUBMISSION_PENDING
    assert c.state == State.SUBMISSION_PENDING
    return c


class _StepClock:
    """Counts sleeps so tests can verify poll cadence without real time."""
    def __init__(self):
        self.calls: list[float] = []

    def __call__(self, secs: float) -> None:
        self.calls.append(secs)


# ---------------------------------------------------------------------------
# REQUIRED: passthrough when no signal present
# ---------------------------------------------------------------------------

def test_first_submit_gate_passthrough_when_signal_absent(tmp_path):
    """Empty signal_dir -> NOT_ARMED, gate latched, no polling."""
    sig = tmp_path / "signals"; sig.mkdir()
    c = _coordinator_at_submission_pending()
    clock = _StepClock()

    res = check_first_submit_gate(c, signal_dir=sig, sleep_fn=clock)

    assert res.outcome == FirstSubmitGateOutcome.NOT_ARMED
    assert clock.calls == []                    # no polling
    assert c.first_submit_gate_passed is True   # latched


def test_first_submit_gate_passthrough_when_signal_dir_is_none():
    """signal_dir=None means unattended run; treat as passthrough."""
    c = _coordinator_at_submission_pending()
    clock = _StepClock()
    res = check_first_submit_gate(c, signal_dir=None, sleep_fn=clock)
    assert res.outcome == FirstSubmitGateOutcome.NOT_ARMED
    assert c.first_submit_gate_passed is True


# ---------------------------------------------------------------------------
# REQUIRED: gate blocks when signal present, releases on APPROVE
# ---------------------------------------------------------------------------

def test_first_submit_gate_blocks_when_signal_present(tmp_path):
    """PAUSE present + APPROVE arrives after a few polls -> APPROVED.
    The gate latches, the PAUSE flag is removed, and the poll count
    matches the number of sleeps the operator made us wait."""
    sig = tmp_path / "signals"; sig.mkdir()
    pause = sig / PAUSE_BEFORE_FIRST_SUBMIT
    approve = sig / APPROVE_FIRST_SUBMIT
    pause.write_text("pause")

    c = _coordinator_at_submission_pending()
    clock = _StepClock()

    # On the 3rd sleep call, simulate the operator touching APPROVE.
    def _approve_after_three_polls(secs):
        clock.calls.append(secs)
        if len(clock.calls) == 3:
            approve.write_text("ok")

    res = check_first_submit_gate(c, signal_dir=sig,
                                  sleep_fn=_approve_after_three_polls)

    assert res.outcome == FirstSubmitGateOutcome.APPROVED
    assert res.poll_count == 3
    assert clock.calls == [DEFAULT_POLL_INTERVAL_SEC] * 3
    assert c.first_submit_gate_passed is True
    assert not pause.exists()                   # flag removed


# ---------------------------------------------------------------------------
# REQUIRED: REJECT routes to TERMINAL_ERROR
# ---------------------------------------------------------------------------

def test_first_submit_reject_signal_routes_to_terminal_error(tmp_path):
    """REJECT touch -> dispatch FATAL_ERROR -> TERMINAL_ERROR. Gate is
    NOT latched (because nothing was approved)."""
    from coordinator import State
    sig = tmp_path / "signals"; sig.mkdir()
    (sig / PAUSE_BEFORE_FIRST_SUBMIT).write_text("pause")
    reject = sig / REJECT_FIRST_SUBMIT

    c = _coordinator_at_submission_pending()
    clock = _StepClock()

    def _reject_after_one_poll(secs):
        clock.calls.append(secs)
        if len(clock.calls) == 1:
            reject.write_text("nope")

    res = check_first_submit_gate(c, signal_dir=sig,
                                  sleep_fn=_reject_after_one_poll)

    assert res.outcome == FirstSubmitGateOutcome.REJECTED
    assert res.reason == "first_submission_rejected"
    assert c.state == State.TERMINAL_ERROR
    assert c.first_submit_gate_passed is False  # not latched on reject

    # History records the FATAL_ERROR with the right reason.
    last = c.history[-1]
    payload = last[3]
    assert payload.get("reason") == "first_submission_rejected"


def test_first_submit_reject_wins_when_both_present(tmp_path):
    """Both APPROVE and REJECT touched simultaneously -> REJECT wins
    (fail-safe to no submit). Matches the swap-decision convention."""
    from coordinator import State
    sig = tmp_path / "signals"; sig.mkdir()
    (sig / PAUSE_BEFORE_FIRST_SUBMIT).write_text("pause")
    (sig / APPROVE_FIRST_SUBMIT).write_text("yes")
    (sig / REJECT_FIRST_SUBMIT).write_text("no")

    c = _coordinator_at_submission_pending()
    clock = _StepClock()

    res = check_first_submit_gate(c, signal_dir=sig, sleep_fn=clock)

    assert res.outcome == FirstSubmitGateOutcome.REJECTED
    assert c.state == State.TERMINAL_ERROR
    assert clock.calls == []                    # immediate, no polling


# ---------------------------------------------------------------------------
# REQUIRED: gate fires only once per run
# ---------------------------------------------------------------------------

def test_first_submit_gate_only_fires_once_per_run(tmp_path):
    """After the gate is latched (via APPROVE), subsequent calls are
    no-ops regardless of signal state. Even re-arming the PAUSE flag
    should not re-prompt — the gate is dead for the run lifetime."""
    sig = tmp_path / "signals"; sig.mkdir()
    pause = sig / PAUSE_BEFORE_FIRST_SUBMIT

    c = _coordinator_at_submission_pending()
    c.first_submit_gate_passed = True           # latched on prior submit

    # Re-arm the pause flag — should be ignored.
    pause.write_text("ignored")

    clock = _StepClock()
    res = check_first_submit_gate(c, signal_dir=sig, sleep_fn=clock)

    assert res.outcome == FirstSubmitGateOutcome.ALREADY_PASSED
    assert clock.calls == []
    assert pause.exists()                       # not removed (gate was no-op)


# ---------------------------------------------------------------------------
# REQUIRED: latch persisted across restart
# ---------------------------------------------------------------------------

def test_first_submit_gate_state_persisted_across_restart():
    """After APPROVE latches the gate, the bit lands in coordinator's
    snapshot. A restored coordinator picks it up and the gate is dead.
    Uses an in-memory persistence stub for hermeticity."""
    from coordinator import Coordinator, Event, Persistence

    class _MemPersist(Persistence):
        def __init__(self):
            self.snap = None
        def save(self, data):
            self.snap = dict(data)
        def load(self):
            return self.snap
        def clear(self):
            self.snap = None

    p = _MemPersist()
    c1 = Coordinator(persistence=p)
    c1.dispatch(Event.INITIALIZED)
    c1.dispatch(Event.EVAL_TRIGGER_FIRED)
    c1.dispatch(Event.EVAL_STARTED)
    c1.dispatch(Event.EVAL_PASSED)
    c1.mark_first_submit_gate_passed()
    assert p.snap is not None
    assert p.snap["first_submit_gate_passed"] is True

    # Fresh coordinator reads the same snapshot.
    c2 = Coordinator(persistence=p)
    assert c2.first_submit_gate_passed is False  # default before restore
    assert c2.restore() is True
    assert c2.first_submit_gate_passed is True


def test_restore_default_false_when_field_absent():
    """Backwards-compat: snapshots written before this commit lack the
    field. Restore must default to False, not crash."""
    from coordinator import Coordinator, Persistence, State

    class _OldSnapPersist(Persistence):
        def load(self):
            # No first_submit_gate_passed key — pre-follow-up snapshot.
            return {"state": "training"}
        def save(self, data): pass
        def clear(self): pass

    c = Coordinator(persistence=_OldSnapPersist())
    assert c.restore() is True
    assert c.state == State.TRAINING
    assert c.first_submit_gate_passed is False


# ---------------------------------------------------------------------------
# Idempotency + state guards
# ---------------------------------------------------------------------------

def test_mark_first_submit_gate_passed_is_idempotent():
    """Multiple calls = single latch; persistence not re-saved on the
    no-op path."""
    from coordinator import Coordinator, Persistence

    class _CountingPersist(Persistence):
        def __init__(self):
            self.saves = 0
            self.snap = None
        def save(self, data):
            self.saves += 1
            self.snap = data
        def load(self): return self.snap
        def clear(self): self.snap = None

    p = _CountingPersist()
    c = Coordinator(persistence=p)
    c.mark_first_submit_gate_passed()
    first_save_count = p.saves
    c.mark_first_submit_gate_passed()
    c.mark_first_submit_gate_passed()
    assert p.saves == first_save_count          # no extra saves


def test_check_first_submit_gate_rejects_wrong_state(tmp_path):
    """The gate is only meaningful at SUBMISSION_PENDING. Calling it
    elsewhere is a driver bug; raise rather than silently allow."""
    from coordinator import Coordinator, Event
    sig = tmp_path / "signals"; sig.mkdir()
    c = Coordinator()
    c.dispatch(Event.INITIALIZED)               # TRAINING, not SUBMISSION_PENDING
    with pytest.raises(RuntimeError, match="SUBMISSION_PENDING"):
        check_first_submit_gate(c, signal_dir=sig)


def test_max_polls_raises_on_exhaustion(tmp_path):
    """Test-only: bounded poll count. PAUSE present, neither APPROVE
    nor REJECT arrives -> TimeoutError after max_polls iterations.
    Production uses max_polls=None (poll forever)."""
    sig = tmp_path / "signals"; sig.mkdir()
    (sig / PAUSE_BEFORE_FIRST_SUBMIT).write_text("pause")
    c = _coordinator_at_submission_pending()
    clock = _StepClock()
    with pytest.raises(TimeoutError, match="poll budget"):
        check_first_submit_gate(c, signal_dir=sig, sleep_fn=clock,
                                max_polls=4)
    assert len(clock.calls) == 4


# ---------------------------------------------------------------------------
# Inert isolation
# ---------------------------------------------------------------------------

def test_no_train_v1_import():
    src = Path(operator_gates.__file__).read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "train_v1" not in alias.name
        if isinstance(node, ast.ImportFrom):
            assert node.module is None or "train_v1" not in node.module
    assert not hasattr(operator_gates, "train_v1")


def test_no_gate_keys_exposure():
    src = Path(operator_gates.__file__).read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert node.id != "GATE_KEYS"
            assert node.id != "ARCH_INVARIANTS"
        if isinstance(node, ast.Attribute):
            assert node.attr != "GATE_KEYS"
            assert node.attr != "ARCH_INVARIANTS"
    assert not hasattr(operator_gates, "GATE_KEYS")
    assert not hasattr(operator_gates, "ARCH_INVARIANTS")
