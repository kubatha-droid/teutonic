"""Tests for submit_flow.py (Step 16c).

Required cases per spec:
  - test_seen_set_unreachable_blocks_submit
  - test_hotkey_burned_short_circuit
  - test_hotkey_fresh_happy_path
  - test_sanitization_fail_after_eval_pass_routes_to_terminal_error
  - test_ordering_r2_check_before_sanitize
  - test_restart_during_submit_in_flight_with_hotkey_now_seen
  - test_restart_during_submit_in_flight_with_hotkey_still_fresh
  - test_restart_during_submit_in_flight_with_r2_unreachable

Plus isolation discipline + parse_seen_payload edge cases.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

_TEUTONIC = Path(__file__).resolve().parent.parent
if str(_TEUTONIC) not in sys.path:
    sys.path.insert(0, str(_TEUTONIC))

import submit_flow
from submit_flow import (
    SubmitResult,
    SubmitWedgedError,
    VALIDATOR_SEEN_KEY,
    is_hotkey_burned,
    parse_seen_payload,
    restore_submit_in_flight,
    run_submit_flow,
)


# ---------------------------------------------------------------------------
# Constants used by tests
# ---------------------------------------------------------------------------

HOTKEY_OURS = "5HgDyvFUXW3NS46dQ45HiJvE3YUGPJt483xCy57qSCD9WZRa"  # subnet3@3
HOTKEY_OTHER = "5DhAqMpdYNWyHxdW64S23SeESabdHKFWXJph693obp8BNKsi"  # iotaminer

VOCAB = 256
HIDDEN = 32


# ---------------------------------------------------------------------------
# Stage builder (same shape as eval_gate's tests)
# ---------------------------------------------------------------------------

def _write_good_stage(stage: Path) -> None:
    cfg = {
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": HIDDEN,
        "vocab_size": VOCAB,
        "tie_word_embeddings": True,
    }
    (stage / "config.json").write_text(json.dumps(cfg, indent=2))
    sd = {
        "model.embed_tokens.weight": torch.zeros((VOCAB, HIDDEN), dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.ones((HIDDEN,), dtype=torch.bfloat16),
    }
    save_file(sd, str(stage / "model.safetensors"))


def _bring_to_submission_pending(coordinator):
    """Fast-forward the coordinator to SUBMISSION_PENDING via the
    happy-path transitions defined in 16a's table."""
    from coordinator import Event
    coordinator.dispatch(Event.INITIALIZED)
    coordinator.dispatch(Event.EVAL_TRIGGER_FIRED)
    coordinator.dispatch(Event.EVAL_STARTED)
    coordinator.dispatch(Event.EVAL_PASSED)


def _bring_to_submission_in_flight(coordinator):
    """Fast-forward to SUBMISSION_IN_FLIGHT (pre-crash position)."""
    from coordinator import Event
    _bring_to_submission_pending(coordinator)
    coordinator.dispatch(Event.SUBMIT_BUILD_DONE)


# ---------------------------------------------------------------------------
# parse_seen_payload edge cases
# ---------------------------------------------------------------------------

def test_parse_seen_payload_valid_dict():
    s = parse_seen_payload({"hotkeys": [HOTKEY_OURS, HOTKEY_OTHER],
                             "updated_at": 12345})
    assert s == {HOTKEY_OURS, HOTKEY_OTHER}


def test_parse_seen_payload_valid_bytes():
    raw = json.dumps({"hotkeys": [HOTKEY_OURS]}).encode()
    assert parse_seen_payload(raw) == {HOTKEY_OURS}


def test_parse_seen_payload_invalid_json_returns_none():
    assert parse_seen_payload(b"not-json") is None
    assert parse_seen_payload(b"\xff\xfe\x00") is None


def test_parse_seen_payload_missing_hotkeys_key_returns_none():
    assert parse_seen_payload({"other_key": []}) is None


def test_parse_seen_payload_wrong_types_return_none():
    # hotkeys is not a list
    assert parse_seen_payload({"hotkeys": "AKIA..."}) is None
    # hotkeys contains non-strings
    assert parse_seen_payload({"hotkeys": [1, 2, 3]}) is None
    # top-level is not a dict
    assert parse_seen_payload([HOTKEY_OURS]) is None


def test_validator_seen_key_matches_audit():
    """The constant must match what the validator writes (validator.py:1017)."""
    assert VALIDATOR_SEEN_KEY == "state/seen_hotkeys.json"


# ---------------------------------------------------------------------------
# is_hotkey_burned three-valued logic
# ---------------------------------------------------------------------------

def test_is_hotkey_burned_unreachable_when_seen_is_none():
    burned, reason = is_hotkey_burned(None, HOTKEY_OURS)
    assert burned is None
    assert reason == "seen_set_unreachable"


def test_is_hotkey_burned_true_when_in_set():
    burned, reason = is_hotkey_burned({HOTKEY_OURS, HOTKEY_OTHER}, HOTKEY_OURS)
    assert burned is True
    assert reason == "hotkey_in_seen_set"


def test_is_hotkey_burned_false_when_fresh():
    burned, reason = is_hotkey_burned({HOTKEY_OTHER}, HOTKEY_OURS)
    assert burned is False
    assert reason == "fresh"


# ---------------------------------------------------------------------------
# REQUIRED: seen-set-unreachable blocks submit (fail-closed)
# ---------------------------------------------------------------------------

def test_seen_set_unreachable_blocks_submit(tmp_path: Path):
    """If the seen-set read fails, no submit attempt occurs and the
    coordinator transitions out of SUBMISSION_PENDING with a HOTKEY_BURNED
    payload carrying reason='seen_set_unreachable'."""
    from coordinator import Coordinator, State
    stage = tmp_path / "stage"; stage.mkdir(); _write_good_stage(stage)
    c = Coordinator()
    _bring_to_submission_pending(c)

    submit_called = []
    sanitize_called = []

    def _read_seen():
        raise ConnectionError("simulated R2 outage")

    def _sanitize(_p):
        sanitize_called.append(_p)

    def _submit():
        submit_called.append(True)
        return {"success": True}

    result = run_submit_flow(
        c, hotkey=HOTKEY_OURS,
        challenger_path=stage,
        read_seen_fn=_read_seen,
        submit_fn=_submit,
        sanitize_fn=_sanitize,
    )
    # No submit attempt.
    assert submit_called == []
    # Sanitization NOT run — fail-closed precedes sanitization rerun.
    assert sanitize_called == []
    # Coordinator transitioned out of SUBMISSION_PENDING via HOTKEY_BURNED.
    # Per existing FSM table: HOTKEY_BURNED from SUBMISSION_PENDING -> TRAINING.
    assert c.state == State.TRAINING
    assert result.seen_set_outcome == "seen_set_unreachable"
    assert result.payload["reason"] == "seen_set_unreachable"
    # History records the dispatched event with the reason payload.
    last = c.history[-1]
    assert last[2].value == "hotkey_burned"
    assert last[3]["reason"] == "seen_set_unreachable"


def test_seen_set_unreachable_via_parse_failure_blocks_submit(tmp_path: Path):
    """A read that succeeds but returns a malformed blob is also
    'unreachable' for safety purposes."""
    from coordinator import Coordinator, State
    stage = tmp_path / "stage"; stage.mkdir(); _write_good_stage(stage)
    c = Coordinator()
    _bring_to_submission_pending(c)

    def _read_seen():
        return parse_seen_payload(b"corrupt-not-json")  # returns None

    submit_called = []
    result = run_submit_flow(
        c, hotkey=HOTKEY_OURS,
        challenger_path=stage,
        read_seen_fn=_read_seen,
        submit_fn=lambda: submit_called.append(True) or {"success": True},
        sanitize_fn=lambda _p: None,
    )
    assert submit_called == []
    assert result.seen_set_outcome == "seen_set_unreachable"


# ---------------------------------------------------------------------------
# REQUIRED: hotkey-burned short-circuit
# ---------------------------------------------------------------------------

def test_hotkey_burned_short_circuit(tmp_path: Path):
    """Hotkey already in the seen set: short-circuit before sanitization
    rerun, before submit work."""
    from coordinator import Coordinator, State
    stage = tmp_path / "stage"; stage.mkdir(); _write_good_stage(stage)
    c = Coordinator()
    _bring_to_submission_pending(c)

    submit_called = []
    sanitize_called = []
    result = run_submit_flow(
        c, hotkey=HOTKEY_OURS,
        challenger_path=stage,
        read_seen_fn=lambda: {HOTKEY_OURS, HOTKEY_OTHER},  # ours is burned
        submit_fn=lambda: submit_called.append(True) or {"success": True},
        sanitize_fn=lambda _p: sanitize_called.append(_p),
    )
    assert submit_called == [], "submit must not run when hotkey is burned"
    assert sanitize_called == [], "sanitize must not re-run when hotkey is burned"
    assert c.state == State.TRAINING
    assert result.seen_set_outcome == "hotkey_in_seen_set"
    assert result.payload["reason"] == "hotkey_in_seen_set"


# ---------------------------------------------------------------------------
# REQUIRED: hotkey-fresh happy path
# ---------------------------------------------------------------------------

def test_hotkey_fresh_happy_path(tmp_path: Path):
    """Fresh hotkey + sanitization passes + submit succeeds:
    SUBMISSION_PENDING -> SUBMISSION_IN_FLIGHT -> AWAITING_VALIDATION."""
    from coordinator import Coordinator, State
    stage = tmp_path / "stage"; stage.mkdir(); _write_good_stage(stage)
    c = Coordinator()
    _bring_to_submission_pending(c)

    submit_invocations = []
    sanitize_invocations = []
    result = run_submit_flow(
        c, hotkey=HOTKEY_OURS,
        challenger_path=stage,
        read_seen_fn=lambda: {HOTKEY_OTHER},  # ours is fresh
        submit_fn=lambda: submit_invocations.append(True) or {
            "success": True, "challenger_repo": "taoism99/Teutonic-VIII-x",
            "block": 12345,
        },
        sanitize_fn=lambda p: sanitize_invocations.append(p),
    )
    assert sanitize_invocations == [Path(stage)], \
        "sanitize must run before submit (defense in depth)"
    assert submit_invocations == [True]
    assert c.state == State.AWAITING_VALIDATION
    assert result.submit_succeeded
    assert result.sanitization_passed
    assert result.payload["challenger_repo"] == "taoism99/Teutonic-VIII-x"


# ---------------------------------------------------------------------------
# REQUIRED: sanitization fail after eval pass -> TERMINAL_ERROR
# ---------------------------------------------------------------------------

def test_sanitization_fail_after_eval_pass_routes_to_terminal_error(tmp_path: Path):
    """Submit-time sanitize failing on an artifact that passed eval is an
    integrity bug. The coordinator must escalate to TERMINAL_ERROR
    rather than treat it as routine SUBMIT_REJECTED."""
    from coordinator import Coordinator, State
    stage = tmp_path / "stage"; stage.mkdir(); _write_good_stage(stage)
    c = Coordinator()
    _bring_to_submission_pending(c)

    def _bad_sanitize(_p):
        raise AssertionError("integrity violation: corruption between eval and submit")

    submit_called = []
    result = run_submit_flow(
        c, hotkey=HOTKEY_OURS,
        challenger_path=stage,
        read_seen_fn=lambda: set(),  # empty seen set: ours is fresh
        submit_fn=lambda: submit_called.append(True) or {"success": True},
        sanitize_fn=_bad_sanitize,
    )
    assert submit_called == [], \
        "submit must NOT run when post-eval sanitize fails"
    assert c.state == State.TERMINAL_ERROR, \
        f"sanitize-after-eval failure must escalate to TERMINAL_ERROR, got {c.state}"
    assert result.reason == "sanitize_after_eval_failed"


# ---------------------------------------------------------------------------
# REQUIRED: ordering — R2 check precedes sanitization
# ---------------------------------------------------------------------------

def test_ordering_r2_check_before_sanitize(tmp_path: Path):
    """When the seen-set is unreachable, sanitize must NOT be called.
    The cheap R2 check fail-closes early so we don't burn the more
    expensive sanitization work."""
    from coordinator import Coordinator
    stage = tmp_path / "stage"; stage.mkdir(); _write_good_stage(stage)
    c = Coordinator()
    _bring_to_submission_pending(c)

    call_order = []

    def _read_seen():
        call_order.append("read_seen")
        return None  # unreachable

    def _sanitize(_p):
        call_order.append("sanitize")

    def _submit():
        call_order.append("submit")
        return {"success": True}

    run_submit_flow(
        c, hotkey=HOTKEY_OURS,
        challenger_path=stage,
        read_seen_fn=_read_seen,
        submit_fn=_submit,
        sanitize_fn=_sanitize,
    )
    # Only read_seen was called; the rest were short-circuited.
    assert call_order == ["read_seen"], \
        f"unexpected order {call_order} — R2 check must precede sanitize"


def test_ordering_sanitize_before_submit_on_fresh_hotkey(tmp_path: Path):
    """When hotkey is fresh, sanitize MUST be called before submit
    (defense in depth — never bypass)."""
    from coordinator import Coordinator
    stage = tmp_path / "stage"; stage.mkdir(); _write_good_stage(stage)
    c = Coordinator()
    _bring_to_submission_pending(c)

    call_order = []
    run_submit_flow(
        c, hotkey=HOTKEY_OURS,
        challenger_path=stage,
        read_seen_fn=lambda: (call_order.append("read_seen") or set()),
        submit_fn=lambda: (call_order.append("submit") or {"success": True}),
        sanitize_fn=lambda _p: call_order.append("sanitize"),
    )
    # All three ran in order.
    assert call_order == ["read_seen", "sanitize", "submit"]


# ---------------------------------------------------------------------------
# REQUIRED: restart-recovery cases
# ---------------------------------------------------------------------------

def test_restart_during_submit_in_flight_with_hotkey_now_seen(tmp_path: Path):
    """Restart finds our hotkey already in seen → validator processed
    the prior submit before the crash. Synthesize SUBMIT_SUCCESS."""
    from coordinator import Coordinator, State
    c = Coordinator()
    _bring_to_submission_in_flight(c)
    assert c.state == State.SUBMISSION_IN_FLIGHT

    result = restore_submit_in_flight(
        c, hotkey=HOTKEY_OURS,
        read_seen_fn=lambda: {HOTKEY_OURS, HOTKEY_OTHER},
    )
    assert c.state == State.AWAITING_VALIDATION
    assert result.submit_succeeded
    assert result.payload["recovery"] == "synthesized_from_seen_set"


def test_restart_during_submit_in_flight_with_hotkey_still_fresh(tmp_path: Path):
    """Restart finds our hotkey absent, R2 reachable. Conservative
    behavior: burn the hotkey via HOTKEY_BURNED with reason
    'restart_during_submit_uncertain' rather than risk a double-submit."""
    from coordinator import Coordinator, State
    c = Coordinator()
    _bring_to_submission_in_flight(c)

    result = restore_submit_in_flight(
        c, hotkey=HOTKEY_OURS,
        read_seen_fn=lambda: {HOTKEY_OTHER},  # ours absent
    )
    # Per existing FSM: HOTKEY_BURNED from SUBMISSION_IN_FLIGHT -> TRAINING.
    assert c.state == State.TRAINING
    assert result.reason == "restart_during_submit_uncertain"
    last = c.history[-1]
    assert last[2].value == "hotkey_burned"
    assert last[3]["reason"] == "restart_during_submit_uncertain"


def test_restart_during_submit_in_flight_with_r2_unreachable(tmp_path: Path):
    """Restart can't read seen → wedged + surfaced. SubmitWedgedError
    raised; coordinator state unchanged from SUBMISSION_IN_FLIGHT."""
    from coordinator import Coordinator, State
    c = Coordinator()
    _bring_to_submission_in_flight(c)
    state_before = c.state
    history_before = list(c.history)

    with pytest.raises(SubmitWedgedError, match="cannot read seen set"):
        restore_submit_in_flight(
            c, hotkey=HOTKEY_OURS,
            read_seen_fn=lambda: None,
        )
    # State and history are NOT modified.
    assert c.state == state_before == State.SUBMISSION_IN_FLIGHT
    assert c.history == history_before


def test_restart_during_submit_in_flight_with_r2_read_raising(tmp_path: Path):
    """A read function that raises (network reset) is also 'unreachable'
    and must wedge."""
    from coordinator import Coordinator, State
    c = Coordinator()
    _bring_to_submission_in_flight(c)

    def _raising_read():
        raise ConnectionError("simulated reset during recovery")

    with pytest.raises(SubmitWedgedError):
        restore_submit_in_flight(
            c, hotkey=HOTKEY_OURS,
            read_seen_fn=_raising_read,
        )
    assert c.state == State.SUBMISSION_IN_FLIGHT


# ---------------------------------------------------------------------------
# Submit-fn returning rejection
# ---------------------------------------------------------------------------

def test_submit_rejected_routes_to_training(tmp_path: Path):
    """submit_fn returns success=False (e.g. HF upload error, chain
    rejected): SUBMISSION_IN_FLIGHT -> TRAINING via SUBMIT_REJECTED."""
    from coordinator import Coordinator, State
    stage = tmp_path / "stage"; stage.mkdir(); _write_good_stage(stage)
    c = Coordinator()
    _bring_to_submission_pending(c)

    result = run_submit_flow(
        c, hotkey=HOTKEY_OURS,
        challenger_path=stage,
        read_seen_fn=lambda: set(),
        submit_fn=lambda: {"success": False, "reason": "hf_upload_429"},
        sanitize_fn=lambda _p: None,
    )
    assert c.state == State.TRAINING
    assert result.submit_succeeded is False
    assert result.reason == "hf_upload_429"


def test_submit_fn_raising_routes_to_training(tmp_path: Path):
    """submit_fn raising (e.g. bittensor SDK error) is treated as
    SUBMIT_REJECTED — the coordinator stays usable, the operator can
    retry on the next eval-trigger."""
    from coordinator import Coordinator, State
    stage = tmp_path / "stage"; stage.mkdir(); _write_good_stage(stage)
    c = Coordinator()
    _bring_to_submission_pending(c)

    def _raising_submit():
        raise RuntimeError("simulated bittensor RPC error")

    result = run_submit_flow(
        c, hotkey=HOTKEY_OURS,
        challenger_path=stage,
        read_seen_fn=lambda: set(),
        submit_fn=_raising_submit,
        sanitize_fn=lambda _p: None,
    )
    assert c.state == State.TRAINING
    assert result.submit_succeeded is False


# ---------------------------------------------------------------------------
# State precondition
# ---------------------------------------------------------------------------

def test_run_submit_flow_requires_submission_pending():
    from coordinator import Coordinator
    c = Coordinator()
    with pytest.raises(RuntimeError, match="SUBMISSION_PENDING"):
        run_submit_flow(
            c, hotkey=HOTKEY_OURS, challenger_path="/tmp/nonexistent",
            read_seen_fn=lambda: set(),
            submit_fn=lambda: {"success": True},
            sanitize_fn=lambda _p: None,
        )


def test_restore_submit_in_flight_requires_submission_in_flight():
    from coordinator import Coordinator
    c = Coordinator()
    with pytest.raises(RuntimeError, match="SUBMISSION_IN_FLIGHT"):
        restore_submit_in_flight(
            c, hotkey=HOTKEY_OURS, read_seen_fn=lambda: set(),
        )


# ---------------------------------------------------------------------------
# Isolation discipline
# ---------------------------------------------------------------------------

def test_submit_flow_does_not_import_train_v1():
    import ast
    tree = ast.parse(Path(submit_flow.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module != "train_v1", (
                f"submit_flow.py imports from train_v1 at line {node.lineno}"
            )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "train_v1", (
                    f"submit_flow.py imports train_v1 at line {node.lineno}"
                )


def test_submit_flow_does_not_expose_gate_keys_or_arch_invariants():
    assert not hasattr(submit_flow, "GATE_KEYS")
    assert not hasattr(submit_flow, "ARCH_INVARIANTS")
