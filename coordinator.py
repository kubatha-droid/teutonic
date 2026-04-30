"""Training coordinator + FSM (Step 16a).

Pure state-machine module — inert until 16b wires the eval gate. Defines:

- A closed `State` enum covering every distinguishable phase the run can
  be in. "Closed" = adding a state requires touching the enum, the
  `TRANSITIONS` table, and the test table together. The intentional
  coupling is what stops drift from "we silently no-op'd this case" bugs.
- A closed `Event` enum for every signal the coordinator can receive.
- An exhaustive `TRANSITIONS` table keyed by `(state, event)`. Every key
  has a single defined next-state; lookups for keys not in the table
  raise `InvalidTransition`. There are no wildcard/default handlers and
  there are no silent no-ops; intentional self-loops are written as
  `(STATE, EVENT) -> STATE` entries.
- A `Persistence` interface (signatures + docstrings + a `NoOpPersistence`
  default impl). 16c (seen-set restart-recovery) and 16d (watcher
  state) will land bodies on top; the interface is fixed here so the
  coordinator's data model isn't reshaped later.

This module deliberately does NOT import from train_v1.py and does NOT
own GATE_KEYS / ARCH_INVARIANTS. Those are validator-gate properties of
the king's HF config; they live in train_v1.py and never roundtrip
through the FSM. The coordinator is concerned with run-state
transitions, nothing about model shape.

Step 16a is inert: train_v1.py does not import this module. 16b will be
the first integration point.
"""
from __future__ import annotations

import logging
import time
from enum import Enum
from typing import Optional

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# States — closed set
# ---------------------------------------------------------------------------

class State(str, Enum):
    """All phases the training coordinator can be in.

    Naming reflects what is happening, not abstract phases. If you find
    yourself wanting "abstract" or "phase_3", you're missing a state.
    """
    # Coordinator constructed but init has not run.
    IDLE = "idle"
    # Training loop active: optimizer.step running, LR schedule advancing.
    TRAINING = "training"
    # Tier-1 trigger fired (smoothed loss < king_nll + margin); eval queued
    # but not yet started (e.g., GPU lock not yet acquired).
    EVAL_PENDING = "eval_pending"
    # Paired bootstrap eval against current king is running.
    EVAL_RUNNING = "eval_running"
    # Eval mu_hat >= submit threshold; submission build (sanitize, stage,
    # whitelist) is queued.
    SUBMISSION_PENDING = "submission_pending"
    # Uploading staging dir to HF and committing reveal to chain.
    SUBMISSION_IN_FLIGHT = "submission_in_flight"
    # Chain reveal complete; waiting for validator's verdict on our
    # submission.
    AWAITING_VALIDATION = "awaiting_validation"
    # Significant new-king gap detected; 5-min decision window.
    SWAP_DECISION = "swap_decision"
    # Option-α full restart in progress: optimizer state reset, RNG reset,
    # tokens_consumed=0; dataloader cursor and held-out shards preserved.
    SWAPPING = "swapping"
    # Graceful shutdown requested; draining watchers and final saves.
    STOPPING = "stopping"
    # Clean shutdown complete (terminal good state).
    STOPPED = "stopped"
    # Unrecoverable error (terminal bad state).
    TERMINAL_ERROR = "terminal_error"


TERMINAL_STATES: frozenset[State] = frozenset({State.STOPPED, State.TERMINAL_ERROR})


# ---------------------------------------------------------------------------
# Events — closed set
# ---------------------------------------------------------------------------

class Event(str, Enum):
    """Every signal the coordinator can receive.

    Naming is past-tense ("eval_passed") to reflect that events represent
    things that have *already happened* — the FSM responds, it doesn't
    drive the side effect.
    """
    # Init complete (model loaded, watchers spawned). IDLE -> TRAINING.
    INITIALIZED = "initialized"
    # Tier-1 eval gate trigger (smoothed loss < king_nll + margin).
    # TRAINING -> EVAL_PENDING.
    EVAL_TRIGGER_FIRED = "eval_trigger_fired"
    # Eval has acquired its resources (GPU lock) and started.
    # EVAL_PENDING -> EVAL_RUNNING.
    EVAL_STARTED = "eval_started"
    # Bootstrap LCB on mu_hat >= submit_threshold_mu_hat.
    # EVAL_RUNNING -> SUBMISSION_PENDING.
    EVAL_PASSED = "eval_passed"
    # LCB below threshold. EVAL_RUNNING -> TRAINING.
    EVAL_FAILED = "eval_failed"
    # Eval crashed (network, OOM, etc.). EVAL_*/SUBMISSION_PENDING -> TRAINING.
    EVAL_ERROR = "eval_error"
    # Bridge (Step 16-bridge + 17): eval crossed threshold AND a candidate
    # was added to the pool, but no signals/HOTKEY_READY exists, so the
    # operator hasn't authorized submission yet. Semantically "passed but
    # stockpiled, not submitting now". EVAL_RUNNING -> TRAINING.
    # Distinct from EVAL_FAILED: that means the eval did not pass; this
    # means it passed and we chose not to submit. Surface in run history
    # as a positive event; future operators reading the log should not
    # confuse stockpile decisions with eval failures.
    EVAL_STOCKPILED = "eval_stockpiled"
    # Sanitization + staging built; ready to upload.
    # SUBMISSION_PENDING -> SUBMISSION_IN_FLIGHT.
    SUBMIT_BUILD_DONE = "submit_build_done"
    # Chain reveal accepted. SUBMISSION_IN_FLIGHT -> AWAITING_VALIDATION.
    SUBMIT_SUCCESS = "submit_success"
    # Submission rejected (HF upload error, chain rejection, sanitization gate).
    # SUBMISSION_*/IN_FLIGHT -> TRAINING.
    SUBMIT_REJECTED = "submit_rejected"
    # Pre-flight seen-set check: this hotkey already submitted this cycle.
    # SUBMISSION_PENDING/IN_FLIGHT -> TRAINING.
    HOTKEY_BURNED = "hotkey_burned"
    # Validator picked up our submission and accepted it.
    # AWAITING_VALIDATION -> TRAINING.
    VALIDATION_ACCEPTED = "validation_accepted"
    # Validator rejected. AWAITING_VALIDATION -> TRAINING.
    VALIDATION_REJECTED = "validation_rejected"
    # King watcher saw the dashboard king change. While in TRAINING this
    # triggers swap-decision; in other active states the watcher buffers
    # and the FSM self-loops (decision happens after we return to TRAINING).
    NEW_KING_DETECTED = "new_king_detected"
    # Recommit watcher acted (king_hash refreshed in active verdict.json,
    # rebroadcast to chain). FSM self-loops in submit/awaiting states; the
    # watcher's work is async and doesn't change run-state.
    RECOMMIT_DETECTED = "recommit_detected"
    # Operator approved (or 5-min default-on-timeout). SWAP_DECISION -> SWAPPING.
    SWAP_APPROVED = "swap_approved"
    # Operator rejected. SWAP_DECISION -> TRAINING.
    SWAP_REJECTED = "swap_rejected"
    # Swap reset finished (optimizer/RNG/tokens reset; cursor preserved).
    # SWAPPING -> TRAINING.
    SWAP_COMPLETE = "swap_complete"
    # Total token budget exhausted. TRAINING -> STOPPING.
    TOKEN_BUDGET_REACHED = "token_budget_reached"
    # A watcher subprocess died. Self-loop while the manager respawns.
    WATCHER_DIED = "watcher_died"
    # A watcher subprocess was successfully restarted. Self-loop.
    WATCHER_RESTARTED = "watcher_restarted"
    # Operator/signal-handler asked for clean shutdown. -> STOPPING.
    SHUTDOWN_REQUESTED = "shutdown_requested"
    # All draining done. STOPPING -> STOPPED.
    SHUTDOWN_COMPLETE = "shutdown_complete"
    # Unrecoverable error. -> TERMINAL_ERROR.
    FATAL_ERROR = "fatal_error"


# ---------------------------------------------------------------------------
# Transition table — every legal (state, event) pair
# ---------------------------------------------------------------------------
# Keys not in this dict are illegal and raise InvalidTransition. There is
# no default/wildcard. Self-loops (e.g., (TRAINING, WATCHER_DIED) -> TRAINING)
# are explicit entries — never silent no-ops.

TRANSITIONS: dict[tuple[State, Event], State] = {
    # IDLE
    (State.IDLE, Event.INITIALIZED): State.TRAINING,
    (State.IDLE, Event.SHUTDOWN_REQUESTED): State.STOPPING,
    (State.IDLE, Event.FATAL_ERROR): State.TERMINAL_ERROR,

    # TRAINING
    (State.TRAINING, Event.EVAL_TRIGGER_FIRED): State.EVAL_PENDING,
    (State.TRAINING, Event.NEW_KING_DETECTED): State.SWAP_DECISION,
    (State.TRAINING, Event.TOKEN_BUDGET_REACHED): State.STOPPING,
    (State.TRAINING, Event.SHUTDOWN_REQUESTED): State.STOPPING,
    (State.TRAINING, Event.FATAL_ERROR): State.TERMINAL_ERROR,
    (State.TRAINING, Event.WATCHER_DIED): State.TRAINING,
    (State.TRAINING, Event.WATCHER_RESTARTED): State.TRAINING,
    (State.TRAINING, Event.RECOMMIT_DETECTED): State.TRAINING,

    # EVAL_PENDING
    (State.EVAL_PENDING, Event.EVAL_STARTED): State.EVAL_RUNNING,
    (State.EVAL_PENDING, Event.EVAL_ERROR): State.TRAINING,
    (State.EVAL_PENDING, Event.SHUTDOWN_REQUESTED): State.STOPPING,
    (State.EVAL_PENDING, Event.FATAL_ERROR): State.TERMINAL_ERROR,
    (State.EVAL_PENDING, Event.WATCHER_DIED): State.EVAL_PENDING,
    (State.EVAL_PENDING, Event.WATCHER_RESTARTED): State.EVAL_PENDING,
    (State.EVAL_PENDING, Event.RECOMMIT_DETECTED): State.EVAL_PENDING,
    (State.EVAL_PENDING, Event.NEW_KING_DETECTED): State.EVAL_PENDING,

    # EVAL_RUNNING
    (State.EVAL_RUNNING, Event.EVAL_PASSED): State.SUBMISSION_PENDING,
    (State.EVAL_RUNNING, Event.EVAL_FAILED): State.TRAINING,
    (State.EVAL_RUNNING, Event.EVAL_ERROR): State.TRAINING,
    (State.EVAL_RUNNING, Event.EVAL_STOCKPILED): State.TRAINING,
    (State.EVAL_RUNNING, Event.SHUTDOWN_REQUESTED): State.STOPPING,
    (State.EVAL_RUNNING, Event.FATAL_ERROR): State.TERMINAL_ERROR,
    (State.EVAL_RUNNING, Event.WATCHER_DIED): State.EVAL_RUNNING,
    (State.EVAL_RUNNING, Event.WATCHER_RESTARTED): State.EVAL_RUNNING,
    (State.EVAL_RUNNING, Event.RECOMMIT_DETECTED): State.EVAL_RUNNING,
    (State.EVAL_RUNNING, Event.NEW_KING_DETECTED): State.EVAL_RUNNING,

    # SUBMISSION_PENDING
    (State.SUBMISSION_PENDING, Event.SUBMIT_BUILD_DONE): State.SUBMISSION_IN_FLIGHT,
    (State.SUBMISSION_PENDING, Event.SUBMIT_REJECTED): State.TRAINING,
    (State.SUBMISSION_PENDING, Event.HOTKEY_BURNED): State.TRAINING,
    (State.SUBMISSION_PENDING, Event.SHUTDOWN_REQUESTED): State.STOPPING,
    (State.SUBMISSION_PENDING, Event.FATAL_ERROR): State.TERMINAL_ERROR,
    (State.SUBMISSION_PENDING, Event.WATCHER_DIED): State.SUBMISSION_PENDING,
    (State.SUBMISSION_PENDING, Event.WATCHER_RESTARTED): State.SUBMISSION_PENDING,
    (State.SUBMISSION_PENDING, Event.RECOMMIT_DETECTED): State.SUBMISSION_PENDING,
    (State.SUBMISSION_PENDING, Event.NEW_KING_DETECTED): State.SUBMISSION_PENDING,

    # SUBMISSION_IN_FLIGHT
    (State.SUBMISSION_IN_FLIGHT, Event.SUBMIT_SUCCESS): State.AWAITING_VALIDATION,
    (State.SUBMISSION_IN_FLIGHT, Event.SUBMIT_REJECTED): State.TRAINING,
    (State.SUBMISSION_IN_FLIGHT, Event.HOTKEY_BURNED): State.TRAINING,
    (State.SUBMISSION_IN_FLIGHT, Event.SHUTDOWN_REQUESTED): State.STOPPING,
    (State.SUBMISSION_IN_FLIGHT, Event.FATAL_ERROR): State.TERMINAL_ERROR,
    (State.SUBMISSION_IN_FLIGHT, Event.WATCHER_DIED): State.SUBMISSION_IN_FLIGHT,
    (State.SUBMISSION_IN_FLIGHT, Event.WATCHER_RESTARTED): State.SUBMISSION_IN_FLIGHT,
    (State.SUBMISSION_IN_FLIGHT, Event.RECOMMIT_DETECTED): State.SUBMISSION_IN_FLIGHT,
    (State.SUBMISSION_IN_FLIGHT, Event.NEW_KING_DETECTED): State.SUBMISSION_IN_FLIGHT,

    # AWAITING_VALIDATION
    (State.AWAITING_VALIDATION, Event.VALIDATION_ACCEPTED): State.TRAINING,
    (State.AWAITING_VALIDATION, Event.VALIDATION_REJECTED): State.TRAINING,
    (State.AWAITING_VALIDATION, Event.RECOMMIT_DETECTED): State.AWAITING_VALIDATION,
    (State.AWAITING_VALIDATION, Event.NEW_KING_DETECTED): State.AWAITING_VALIDATION,
    (State.AWAITING_VALIDATION, Event.SHUTDOWN_REQUESTED): State.STOPPING,
    (State.AWAITING_VALIDATION, Event.FATAL_ERROR): State.TERMINAL_ERROR,
    (State.AWAITING_VALIDATION, Event.WATCHER_DIED): State.AWAITING_VALIDATION,
    (State.AWAITING_VALIDATION, Event.WATCHER_RESTARTED): State.AWAITING_VALIDATION,

    # SWAP_DECISION
    (State.SWAP_DECISION, Event.SWAP_APPROVED): State.SWAPPING,
    (State.SWAP_DECISION, Event.SWAP_REJECTED): State.TRAINING,
    (State.SWAP_DECISION, Event.NEW_KING_DETECTED): State.SWAP_DECISION,
    (State.SWAP_DECISION, Event.SHUTDOWN_REQUESTED): State.STOPPING,
    (State.SWAP_DECISION, Event.FATAL_ERROR): State.TERMINAL_ERROR,
    (State.SWAP_DECISION, Event.WATCHER_DIED): State.SWAP_DECISION,
    (State.SWAP_DECISION, Event.WATCHER_RESTARTED): State.SWAP_DECISION,
    (State.SWAP_DECISION, Event.RECOMMIT_DETECTED): State.SWAP_DECISION,

    # SWAPPING
    (State.SWAPPING, Event.SWAP_COMPLETE): State.TRAINING,
    (State.SWAPPING, Event.SHUTDOWN_REQUESTED): State.STOPPING,
    (State.SWAPPING, Event.FATAL_ERROR): State.TERMINAL_ERROR,

    # STOPPING
    (State.STOPPING, Event.SHUTDOWN_COMPLETE): State.STOPPED,
    (State.STOPPING, Event.FATAL_ERROR): State.TERMINAL_ERROR,

    # STOPPED — terminal, no outgoing transitions
    # TERMINAL_ERROR — terminal, no outgoing transitions
}


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class InvalidTransition(Exception):
    """Raised when `dispatch(event)` is called in a state where that
    event has no defined transition. The closed-set contract: you cannot
    silently no-op or invent a wildcard handler later; you must extend
    the enum + transition table + test table together."""

    def __init__(self, state: State, event: Event):
        self.state = state
        self.event = event
        super().__init__(
            f"illegal transition: state={state.value!r} event={event.value!r}; "
            f"add an explicit (state, event) -> next_state entry to "
            f"coordinator.TRANSITIONS if this is intended."
        )


# ---------------------------------------------------------------------------
# Persistence interface (signatures + NoOpPersistence default impl)
# ---------------------------------------------------------------------------
# 16a defines the API; bodies fill in 16c (seen-set restart-recovery)
# and 16d (watcher state). Snapshot is a free-form dict so 16c can extend
# without touching 16a's signatures.

class Persistence:
    """Interface for persisting coordinator run-state across process
    restarts.

    Snapshots are dicts so that 16c can extend the saved state with
    seen-set hotkey records, and 16d can extend with watcher PIDs and
    last-heartbeat timestamps, without reshaping this interface.

    The Coordinator calls `save()` after every successful transition and
    `load()` once on construction (when restoring). `clear()` is called
    after a clean shutdown (STOPPED) so a subsequent fresh launch
    doesn't accidentally pick up the prior run's state.
    """

    def save(self, snapshot: dict) -> None:
        """Persist the snapshot. Must be atomic (e.g., write tmp + rename)
        — a partial write would resurrect a corrupted state on next load."""
        raise NotImplementedError

    def load(self) -> Optional[dict]:
        """Return the most recently saved snapshot, or None if no prior
        session is recoverable. None is a valid normal case (fresh run)
        — never raise on missing file."""
        raise NotImplementedError

    def clear(self) -> None:
        """Discard any persisted snapshot. Called after STOPPED so that
        a fresh launch starts from IDLE."""
        raise NotImplementedError


class NoOpPersistence(Persistence):
    """Default persistence that does nothing. Step 16a uses this so
    Coordinator can be constructed and unit-tested without a filesystem
    or external store. 16c will provide a real implementation."""

    def save(self, snapshot: dict) -> None:
        return None

    def load(self) -> Optional[dict]:
        return None

    def clear(self) -> None:
        return None


# ---------------------------------------------------------------------------
# Coordinator
# ---------------------------------------------------------------------------

class Coordinator:
    """Pure FSM. Receives events, produces state transitions, persists
    snapshots. Does NOT spawn watchers, run eval, or build submissions —
    those are the side-effect runners that 16b through 16f wire into
    `dispatch()`.

    Construction is fresh by default. Call `restore()` to attempt
    resumption from the persistence layer; on restore failure (no prior
    snapshot, or a corrupted snapshot) the coordinator stays IDLE.

    Step 16a is inert — train_v1.py does not import this module.
    """

    def __init__(self, persistence: Optional[Persistence] = None):
        self.state: State = State.IDLE
        self.persistence: Persistence = persistence or NoOpPersistence()
        # (timestamp, from_state, event, payload, to_state)
        self.history: list[tuple[float, State, Event, dict, State]] = []
        # Operator-gate latches (one-shot for the lifetime of a run).
        # Once True, the gate is dead; restart preserves the bit so the
        # gate does not re-fire mid-run.
        self.first_submit_gate_passed: bool = False
        # Bridge: candidate-pool snapshot (list of dicts). The pool
        # itself lives in candidate_pool.CandidatePool; coordinator only
        # carries the serialized form so persistence is centralized.
        # Driver in step 17 reconstructs CandidatePool.deserialize on
        # restore and writes back via set_candidate_pool_snapshot.
        self.candidate_pool_snapshot: list[dict] = []

    def set_candidate_pool_snapshot(self, snap: list[dict]) -> None:
        """Replace the carried candidate-pool snapshot and persist
        immediately. Idempotent on equal input."""
        if self.candidate_pool_snapshot == snap:
            return
        self.candidate_pool_snapshot = list(snap)
        self.persistence.save(self._snapshot())

    def mark_first_submit_gate_passed(self) -> None:
        """Latch the first-submit operator gate. Idempotent. Persists
        immediately so a crash post-approval doesn't re-prompt."""
        if self.first_submit_gate_passed:
            return
        self.first_submit_gate_passed = True
        self.persistence.save(self._snapshot())

    def dispatch(self, event: Event, **payload) -> State:
        """Apply `event` to the current state.

        Returns the resulting state. Raises InvalidTransition when the
        (state, event) pair is not in the transition table. There are no
        silent no-ops; intentional self-loops are explicit table entries.

        Payload kwargs are recorded in `history` for later inspection
        (e.g., 16e's swap decision logic wants the king-NLL payload from
        a NEW_KING_DETECTED event), but they have no behavioral effect on
        the FSM in 16a.
        """
        key = (self.state, event)
        if key not in TRANSITIONS:
            raise InvalidTransition(self.state, event)
        from_state = self.state
        to_state = TRANSITIONS[key]
        self.history.append((time.time(), from_state, event, dict(payload), to_state))
        self.state = to_state
        # Persist after every transition (atomic save handled by impl).
        self.persistence.save(self._snapshot())
        # On clean STOPPED, clear the persisted snapshot so a subsequent
        # launch starts fresh rather than auto-resuming a finished run.
        if to_state == State.STOPPED:
            self.persistence.clear()
        return to_state

    def is_terminal(self) -> bool:
        return self.state in TERMINAL_STATES

    def _snapshot(self) -> dict:
        """Build a serializable snapshot of the coordinator. 16c will
        extend this with seen-set; 16d with watcher state. Keep field
        names stable — downstream persistence implementations may
        version-pin them."""
        return {
            "state": self.state.value,
            "history": [
                (ts, fs.value, ev.value, payload, ts2.value if hasattr(ts2, "value") else ts2)
                for (ts, fs, ev, payload, ts2) in self.history
            ],
            "first_submit_gate_passed": self.first_submit_gate_passed,
            "candidate_pool": list(self.candidate_pool_snapshot),
        }

    def restore(self) -> bool:
        """Attempt to load a prior snapshot from persistence. Returns
        True if a snapshot was found and applied, False otherwise.

        Restore is best-effort: a missing snapshot (None) or a snapshot
        that fails to deserialize is logged and the coordinator stays
        IDLE. This is the right fail-mode for crash recovery — better
        to start fresh than to resume a corrupted state.
        """
        snap = self.persistence.load()
        if snap is None:
            return False
        try:
            saved_state = State(snap["state"])
        except (KeyError, ValueError) as e:
            log.warning("coordinator restore failed (%s); staying IDLE", e)
            return False
        self.state = saved_state
        # Restore operator-gate latches (default False for older
        # snapshots that predate the field).
        self.first_submit_gate_passed = bool(
            snap.get("first_submit_gate_passed", False)
        )
        # Bridge: candidate-pool restore (default empty for older
        # snapshots that predate the field).
        cp = snap.get("candidate_pool", [])
        self.candidate_pool_snapshot = list(cp) if isinstance(cp, list) else []
        # Note: history is intentionally not restored — the snapshot is
        # for state alone. 16c's persistence impl can opt to restore
        # history too, but the test contract for 16a is just `state`.
        return True
