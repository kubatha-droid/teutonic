"""Tests for coordinator.py (Step 16a).

The contract: every (State, Event) pair has exactly one of:
  (1) a defined next-state in TRANSITIONS — exercised here as a positive
      transition test, AND
  (2) absence from TRANSITIONS — exercised here as an InvalidTransition
      rejection test.

Both halves are necessary. The value of an FSM is in its rejections;
"we tested the happy path" lets silent-no-op bugs slip past for years.

The test tables are derived from coordinator.TRANSITIONS, so adding a
new transition automatically gets a positive test; adding a new state
or event automatically gets a rejection test for every pair that wasn't
explicitly added to the table. The closed-set discipline is enforced by
the test generator.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TEUTONIC = Path(__file__).resolve().parent.parent
if str(_TEUTONIC) not in sys.path:
    sys.path.insert(0, str(_TEUTONIC))

from coordinator import (  # noqa: E402
    Coordinator,
    Event,
    InvalidTransition,
    NoOpPersistence,
    Persistence,
    State,
    TERMINAL_STATES,
    TRANSITIONS,
)


# ---------------------------------------------------------------------------
# Generated parametrize tables
# ---------------------------------------------------------------------------

LEGAL_TRANSITIONS = sorted(
    [(from_s, ev, to_s) for (from_s, ev), to_s in TRANSITIONS.items()],
    key=lambda x: (x[0].value, x[1].value),
)

ALL_PAIRS = [(s, e) for s in State for e in Event]
ILLEGAL_PAIRS = sorted(
    [(s, e) for (s, e) in ALL_PAIRS if (s, e) not in TRANSITIONS],
    key=lambda x: (x[0].value, x[1].value),
)


# ---------------------------------------------------------------------------
# Sanity: closed-set invariants
# ---------------------------------------------------------------------------

def test_state_count_locked():
    """Closed set: 12 states. Adding a new state requires extending the
    transition table AND every test that depends on this count."""
    assert len(list(State)) == 12


def test_event_count_locked():
    """Closed set: 24 events.

    Step 17 grew the count from 23 to 24 by adding EVAL_STOCKPILED —
    distinguishing "eval crossed threshold but no HOTKEY_READY signal"
    from EVAL_FAILED (which means the eval actually didn't pass). Any
    further additions need explicit authorization since the FSM is the
    coordination contract for every wired component."""
    assert len(list(Event)) == 24


def test_terminal_states_have_no_outgoing_transitions():
    """STOPPED and TERMINAL_ERROR are absorbing — by definition no
    legal event takes us out. If you find yourself wanting to add one,
    you probably wanted a non-terminal `STOPPED_BUT_RESUMABLE` state
    instead."""
    for s in TERMINAL_STATES:
        outs = [(s, e) for e in Event if (s, e) in TRANSITIONS]
        assert outs == [], (
            f"terminal state {s.value!r} has outgoing transitions: {outs}"
        )


def test_all_pairs_partition_into_legal_and_illegal():
    """Every (state, event) pair must be either in TRANSITIONS or in
    ILLEGAL_PAIRS — never both, never neither."""
    legal_keys = set(TRANSITIONS.keys())
    illegal_keys = set(ILLEGAL_PAIRS)
    assert legal_keys.isdisjoint(illegal_keys)
    assert legal_keys | illegal_keys == set(ALL_PAIRS)


# ---------------------------------------------------------------------------
# Legal transitions — every entry in TRANSITIONS gets a positive test
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("from_state,event,expected_to", LEGAL_TRANSITIONS,
                         ids=lambda v: v.value if hasattr(v, "value") else None)
def test_legal_transition(from_state, event, expected_to):
    """Each entry in TRANSITIONS must produce the documented next-state
    when dispatched from the matching from_state."""
    c = Coordinator()
    c.state = from_state
    result = c.dispatch(event)
    assert result == expected_to
    assert c.state == expected_to


# ---------------------------------------------------------------------------
# Illegal transitions — every (state, event) NOT in TRANSITIONS must reject
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("from_state,event", ILLEGAL_PAIRS,
                         ids=lambda v: v.value if hasattr(v, "value") else None)
def test_illegal_transition_raises(from_state, event):
    """Pairs absent from TRANSITIONS must raise InvalidTransition. No
    silent no-ops, no wildcard handlers."""
    c = Coordinator()
    c.state = from_state
    with pytest.raises(InvalidTransition) as exc_info:
        c.dispatch(event)
    assert exc_info.value.state == from_state
    assert exc_info.value.event == event


# ---------------------------------------------------------------------------
# Coordinator behavior
# ---------------------------------------------------------------------------

def test_starts_in_idle():
    c = Coordinator()
    assert c.state == State.IDLE
    assert c.history == []
    assert not c.is_terminal()


def test_terminal_state_detection():
    c = Coordinator()
    c.state = State.STOPPED
    assert c.is_terminal()
    c.state = State.TERMINAL_ERROR
    assert c.is_terminal()
    c.state = State.TRAINING
    assert not c.is_terminal()


def test_history_records_each_transition():
    c = Coordinator()
    c.dispatch(Event.INITIALIZED)
    c.dispatch(Event.EVAL_TRIGGER_FIRED)
    c.dispatch(Event.EVAL_STARTED)
    assert len(c.history) == 3
    # Each entry is (ts, from_state, event, payload, to_state)
    assert c.history[0][1] == State.IDLE
    assert c.history[0][2] == Event.INITIALIZED
    assert c.history[0][4] == State.TRAINING
    assert c.history[1][1] == State.TRAINING
    assert c.history[1][2] == Event.EVAL_TRIGGER_FIRED
    assert c.history[1][4] == State.EVAL_PENDING
    assert c.history[2][1] == State.EVAL_PENDING
    assert c.history[2][2] == Event.EVAL_STARTED
    assert c.history[2][4] == State.EVAL_RUNNING


def test_history_records_payload():
    """Payload kwargs flow through to history without behavioral effect.
    16e (swap decision) reads king-NLL from NEW_KING_DETECTED payloads."""
    c = Coordinator()
    c.dispatch(Event.INITIALIZED)
    c.dispatch(Event.NEW_KING_DETECTED, king_repo="competitor/Teutonic-VIII-x",
               king_nll=2.51)
    payload = c.history[-1][3]
    assert payload == {"king_repo": "competitor/Teutonic-VIII-x", "king_nll": 2.51}
    # FSM transitioned regardless of payload contents.
    assert c.state == State.SWAP_DECISION


def test_history_unchanged_on_illegal_transition():
    """A rejection must NOT corrupt history or state."""
    c = Coordinator()
    c.dispatch(Event.INITIALIZED)  # IDLE -> TRAINING
    history_before = list(c.history)
    state_before = c.state
    with pytest.raises(InvalidTransition):
        c.dispatch(Event.SWAP_APPROVED)  # illegal from TRAINING
    assert c.history == history_before
    assert c.state == state_before


# ---------------------------------------------------------------------------
# End-to-end happy paths (sanity that the table composes as expected)
# ---------------------------------------------------------------------------

def test_happy_path_eval_pass_submit_validate():
    """The bread-and-butter cycle: IDLE -> TRAINING -> EVAL_PENDING ->
    EVAL_RUNNING -> SUBMISSION_PENDING -> SUBMISSION_IN_FLIGHT ->
    AWAITING_VALIDATION -> TRAINING."""
    c = Coordinator()
    c.dispatch(Event.INITIALIZED)
    assert c.state == State.TRAINING
    c.dispatch(Event.EVAL_TRIGGER_FIRED)
    assert c.state == State.EVAL_PENDING
    c.dispatch(Event.EVAL_STARTED)
    assert c.state == State.EVAL_RUNNING
    c.dispatch(Event.EVAL_PASSED)
    assert c.state == State.SUBMISSION_PENDING
    c.dispatch(Event.SUBMIT_BUILD_DONE)
    assert c.state == State.SUBMISSION_IN_FLIGHT
    c.dispatch(Event.SUBMIT_SUCCESS)
    assert c.state == State.AWAITING_VALIDATION
    c.dispatch(Event.VALIDATION_ACCEPTED)
    assert c.state == State.TRAINING


def test_happy_path_swap_cycle():
    """The competitive-response cycle: TRAINING -> SWAP_DECISION ->
    SWAPPING -> TRAINING. SWAP_REJECTED returns to TRAINING without
    swapping; SWAP_APPROVED commits to the reset."""
    c = Coordinator()
    c.dispatch(Event.INITIALIZED)
    c.dispatch(Event.NEW_KING_DETECTED)
    assert c.state == State.SWAP_DECISION
    c.dispatch(Event.SWAP_APPROVED)
    assert c.state == State.SWAPPING
    c.dispatch(Event.SWAP_COMPLETE)
    assert c.state == State.TRAINING


def test_happy_path_swap_rejected_stays_training():
    c = Coordinator()
    c.dispatch(Event.INITIALIZED)
    c.dispatch(Event.NEW_KING_DETECTED)
    c.dispatch(Event.SWAP_REJECTED)
    assert c.state == State.TRAINING


def test_happy_path_clean_shutdown():
    """IDLE -> TRAINING -> STOPPING -> STOPPED is the clean exit."""
    c = Coordinator()
    c.dispatch(Event.INITIALIZED)
    c.dispatch(Event.SHUTDOWN_REQUESTED)
    assert c.state == State.STOPPING
    c.dispatch(Event.SHUTDOWN_COMPLETE)
    assert c.state == State.STOPPED
    assert c.is_terminal()


def test_happy_path_token_budget_reached():
    c = Coordinator()
    c.dispatch(Event.INITIALIZED)
    c.dispatch(Event.TOKEN_BUDGET_REACHED)
    assert c.state == State.STOPPING
    c.dispatch(Event.SHUTDOWN_COMPLETE)
    assert c.state == State.STOPPED


def test_eval_failed_returns_to_training():
    c = Coordinator()
    c.dispatch(Event.INITIALIZED)
    c.dispatch(Event.EVAL_TRIGGER_FIRED)
    c.dispatch(Event.EVAL_STARTED)
    c.dispatch(Event.EVAL_FAILED)
    assert c.state == State.TRAINING


def test_hotkey_burned_short_circuits_submit():
    """HOTKEY_BURNED bounces submission attempts back to TRAINING. This
    is the seen-set check 16c will wire up."""
    c = Coordinator()
    c.dispatch(Event.INITIALIZED)
    c.dispatch(Event.EVAL_TRIGGER_FIRED)
    c.dispatch(Event.EVAL_STARTED)
    c.dispatch(Event.EVAL_PASSED)
    assert c.state == State.SUBMISSION_PENDING
    c.dispatch(Event.HOTKEY_BURNED)
    assert c.state == State.TRAINING


def test_recommit_in_awaiting_validation_self_loops():
    """Recommit watcher acts on already-submitted artifacts during the
    AWAITING_VALIDATION window. FSM stays put; the watcher's work is
    async."""
    c = Coordinator()
    c.dispatch(Event.INITIALIZED)
    c.dispatch(Event.EVAL_TRIGGER_FIRED)
    c.dispatch(Event.EVAL_STARTED)
    c.dispatch(Event.EVAL_PASSED)
    c.dispatch(Event.SUBMIT_BUILD_DONE)
    c.dispatch(Event.SUBMIT_SUCCESS)
    assert c.state == State.AWAITING_VALIDATION
    c.dispatch(Event.RECOMMIT_DETECTED)
    assert c.state == State.AWAITING_VALIDATION
    c.dispatch(Event.RECOMMIT_DETECTED)
    assert c.state == State.AWAITING_VALIDATION


def test_watcher_died_self_loops_in_active_states():
    """Watcher death does not change run-state — the manager respawns
    asynchronously. Self-loop is the explicit table entry; not a no-op."""
    c = Coordinator()
    c.dispatch(Event.INITIALIZED)
    assert c.state == State.TRAINING
    c.dispatch(Event.WATCHER_DIED)
    assert c.state == State.TRAINING
    c.dispatch(Event.WATCHER_RESTARTED)
    assert c.state == State.TRAINING


def test_fatal_error_from_any_active_state():
    """FATAL_ERROR is legal from every state except STOPPED. (STOPPED is
    a clean terminal — a fatal there means a different kind of bug.)"""
    for s in State:
        if s in (State.STOPPED, State.TERMINAL_ERROR):
            continue
        c = Coordinator()
        c.state = s
        c.dispatch(Event.FATAL_ERROR)
        assert c.state == State.TERMINAL_ERROR


# ---------------------------------------------------------------------------
# Persistence interface
# ---------------------------------------------------------------------------

def test_default_coordinator_uses_noop_persistence():
    c = Coordinator()
    assert isinstance(c.persistence, NoOpPersistence)
    # Save + clear are no-ops; load returns None.
    c.persistence.save({"state": "training"})
    assert c.persistence.load() is None
    c.persistence.clear()


def test_persistence_save_called_after_each_transition():
    """Each successful dispatch must trigger a save with the new snapshot."""
    saves: list[dict] = []

    class _RecordingPersistence(Persistence):
        def save(self, snapshot):
            saves.append(snapshot)
        def load(self):
            return None
        def clear(self):
            pass

    c = Coordinator(persistence=_RecordingPersistence())
    c.dispatch(Event.INITIALIZED)
    c.dispatch(Event.EVAL_TRIGGER_FIRED)
    assert len(saves) == 2
    assert saves[0]["state"] == State.TRAINING.value
    assert saves[1]["state"] == State.EVAL_PENDING.value


def test_persistence_clear_called_on_clean_stopped():
    """When we reach STOPPED, the persistence layer must clear so a
    subsequent fresh launch doesn't auto-resume a finished run."""
    cleared = [False]

    class _ClearTrackingPersistence(Persistence):
        def save(self, snapshot):
            pass
        def load(self):
            return None
        def clear(self):
            cleared[0] = True

    c = Coordinator(persistence=_ClearTrackingPersistence())
    c.dispatch(Event.INITIALIZED)
    c.dispatch(Event.SHUTDOWN_REQUESTED)
    assert cleared[0] is False
    c.dispatch(Event.SHUTDOWN_COMPLETE)
    assert cleared[0] is True


def test_persistence_clear_NOT_called_on_terminal_error():
    """TERMINAL_ERROR must keep the persisted state for forensic analysis.
    Clearing it would make post-mortems impossible."""
    cleared = [False]

    class _ClearTrackingPersistence(Persistence):
        def save(self, snapshot):
            pass
        def load(self):
            return None
        def clear(self):
            cleared[0] = True

    c = Coordinator(persistence=_ClearTrackingPersistence())
    c.dispatch(Event.FATAL_ERROR)
    assert c.state == State.TERMINAL_ERROR
    assert cleared[0] is False


def test_restore_from_snapshot():
    snapshot_box = {"snap": {"state": State.AWAITING_VALIDATION.value, "history": []}}

    class _StoredPersistence(Persistence):
        def save(self, snapshot):
            snapshot_box["snap"] = snapshot
        def load(self):
            return snapshot_box["snap"]
        def clear(self):
            snapshot_box["snap"] = None

    c = Coordinator(persistence=_StoredPersistence())
    assert c.state == State.IDLE
    assert c.restore() is True
    assert c.state == State.AWAITING_VALIDATION


def test_restore_returns_false_when_no_snapshot():
    c = Coordinator()  # NoOpPersistence -> load returns None
    assert c.restore() is False
    assert c.state == State.IDLE


def test_restore_handles_corrupt_snapshot_gracefully():
    """A corrupt snapshot (unknown state value, missing keys) must not
    raise — the coordinator stays IDLE and logs. Crash recovery: better
    to fresh-start than resume a wedged state."""
    class _CorruptPersistence(Persistence):
        def save(self, snapshot):
            pass
        def load(self):
            return {"state": "no_such_state"}
        def clear(self):
            pass

    c = Coordinator(persistence=_CorruptPersistence())
    assert c.restore() is False
    assert c.state == State.IDLE


def test_restore_handles_missing_key_gracefully():
    class _MissingKeyPersistence(Persistence):
        def save(self, snapshot):
            pass
        def load(self):
            return {"history": []}  # no "state" key
        def clear(self):
            pass

    c = Coordinator(persistence=_MissingKeyPersistence())
    assert c.restore() is False
    assert c.state == State.IDLE


# ---------------------------------------------------------------------------
# GATE_KEYS / ARCH_INVARIANTS isolation — coordinator must not own them
# ---------------------------------------------------------------------------

def test_coordinator_does_not_import_gate_keys_or_arch_invariants():
    """Belt-and-braces: the coordinator module must not actually import
    these constants from train_v1. They are model-shape properties of the
    king's HF config and must roundtrip exclusively through the
    validator-gate-match assertion in build_model() — never through the
    state machine.

    We check via three complementary routes: (1) the module's runtime
    namespace must not expose GATE_KEYS / ARCH_INVARIANTS as attributes;
    (2) the AST parse must not contain an Import or ImportFrom node
    referring to train_v1; (3) train_v1 must not be present in
    sys.modules as a side-effect of importing coordinator. Textual
    mentions in docstrings/comments are fine — they document the rule,
    not violate it.
    """
    import ast
    import sys

    # Force a fresh import to make sys.modules state checkable.
    sys.modules.pop("coordinator", None)
    sys.modules.pop("train_v1", None)

    import coordinator as _coord

    # (1) namespace
    assert not hasattr(_coord, "GATE_KEYS"), (
        "coordinator namespace exposes GATE_KEYS — should not be imported here"
    )
    assert not hasattr(_coord, "ARCH_INVARIANTS"), (
        "coordinator namespace exposes ARCH_INVARIANTS — should not be imported here"
    )

    # (2) AST — only flag actual import statements, not docstring text
    tree = ast.parse(Path(_coord.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module != "train_v1", (
                f"coordinator imports from train_v1 at line {node.lineno} — "
                "invert the dependency"
            )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "train_v1", (
                    f"coordinator imports train_v1 at line {node.lineno} — "
                    "invert the dependency"
                )

    # (3) side-effect — importing coordinator must not pull in train_v1
    assert "train_v1" not in sys.modules, (
        "importing coordinator pulled train_v1 into sys.modules — "
        "transitive dependency through some other module breaks isolation"
    )


# ---------------------------------------------------------------------------
# EVAL_STOCKPILED (Step 17 FSM extension)
# ---------------------------------------------------------------------------

def test_eval_stockpiled_event_exists():
    """Step 17 introduces EVAL_STOCKPILED as a separate event from
    EVAL_PASSED / EVAL_FAILED. Surface check: the enum value is exposed
    and routes from EVAL_RUNNING back to TRAINING."""
    assert Event.EVAL_STOCKPILED.value == "eval_stockpiled"
    assert (State.EVAL_RUNNING, Event.EVAL_STOCKPILED) in TRANSITIONS
    assert TRANSITIONS[(State.EVAL_RUNNING, Event.EVAL_STOCKPILED)] == State.TRAINING


def test_eval_stockpiled_dispatch_round_trip():
    """End-to-end: TRAINING -> EVAL_PENDING -> EVAL_RUNNING ->
    (stockpiled) -> TRAINING. The bridge driver follows this path
    when eval crosses threshold but no HOTKEY_READY signal is present."""
    c = Coordinator()
    c.dispatch(Event.INITIALIZED)
    c.dispatch(Event.EVAL_TRIGGER_FIRED)
    c.dispatch(Event.EVAL_STARTED)
    assert c.state == State.EVAL_RUNNING
    c.dispatch(Event.EVAL_STOCKPILED, candidate_id="cand_x", lcb=0.022)
    assert c.state == State.TRAINING
    # History records the stockpile decision with payload.
    last = c.history[-1]
    assert last[2] == Event.EVAL_STOCKPILED
    assert last[3] == {"candidate_id": "cand_x", "lcb": 0.022}


def test_eval_stockpiled_distinct_from_eval_failed():
    """Both route EVAL_RUNNING -> TRAINING but they are different
    events. Audit log readers must be able to tell them apart."""
    assert Event.EVAL_STOCKPILED != Event.EVAL_FAILED
    assert (TRANSITIONS[(State.EVAL_RUNNING, Event.EVAL_STOCKPILED)]
            == TRANSITIONS[(State.EVAL_RUNNING, Event.EVAL_FAILED)])


def test_eval_stockpiled_illegal_from_other_states():
    """EVAL_STOCKPILED only makes sense from EVAL_RUNNING. From any
    other state it must be illegal (caught by the parametrized illegal-
    pair test, but verified explicitly here for documentation)."""
    for s in State:
        if s == State.EVAL_RUNNING:
            continue
        assert (s, Event.EVAL_STOCKPILED) not in TRANSITIONS, (
            f"EVAL_STOCKPILED unexpectedly legal from {s.value}"
        )


def test_eval_stockpiled_payload_round_trips_through_persistence():
    """The bridge driver attaches candidate metadata to the dispatch
    payload so a post-mortem run reconstruction can identify which
    candidate was stockpiled in which window."""
    from coordinator import Persistence
    saved: dict = {}
    class _Mem(Persistence):
        def save(self, data): saved.update(data)
        def load(self): return None
        def clear(self): saved.clear()
    c = Coordinator(persistence=_Mem())
    c.dispatch(Event.INITIALIZED)
    c.dispatch(Event.EVAL_TRIGGER_FIRED)
    c.dispatch(Event.EVAL_STARTED)
    c.dispatch(Event.EVAL_STOCKPILED,
               candidate_id="cand_2026-04-30T03:42:00Z_12.4B",
               lcb=0.022, mu_hat=0.038,
               reason="no_hotkey_ready_signal")
    # History serialized into snapshot.
    history = saved.get("history") or []
    assert any(
        ev == "eval_stockpiled" and payload.get("reason") == "no_hotkey_ready_signal"
        for (_, _, ev, payload, _) in history
    )
