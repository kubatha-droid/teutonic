"""Operator gates for Teutonic-VIII (follow-up to Step 16e).

A small set of one-shot operator-confirmation gates that the driver
checks at high-stakes transitions. Each gate is a signal-file pattern:

  signals/PAUSE_BEFORE_FIRST_SUBMIT  -> arm the gate
  signals/APPROVE_FIRST_SUBMIT       -> proceed
  signals/REJECT_FIRST_SUBMIT        -> abort -> TERMINAL_ERROR

Gates are *latched* in coordinator state (first_submit_gate_passed).
Once approved, the gate is dead for the rest of the run and restart
preserves the latch so the gate does not re-fire mid-run.

Inert isolation:
  - Does NOT import train_v1.
  - Does NOT expose GATE_KEYS / ARCH_INVARIANTS.
  - Does NOT mutate global state at import time.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable, Optional

log = logging.getLogger("operator_gates")


# Default poll cadence — 5s matches the relay spec.
DEFAULT_POLL_INTERVAL_SEC: float = 5.0

# Signal file names (relative to signal_dir).
PAUSE_BEFORE_FIRST_SUBMIT = "PAUSE_BEFORE_FIRST_SUBMIT"
APPROVE_FIRST_SUBMIT = "APPROVE_FIRST_SUBMIT"
REJECT_FIRST_SUBMIT = "REJECT_FIRST_SUBMIT"


class FirstSubmitGateOutcome(Enum):
    NOT_ARMED = "not_armed"            # PAUSE flag absent — passthrough
    ALREADY_PASSED = "already_passed"  # latched in coordinator state
    APPROVED = "approved"              # operator touched APPROVE
    REJECTED = "rejected"              # operator touched REJECT (FATAL_ERROR dispatched)


@dataclass
class FirstSubmitGateResult:
    outcome: FirstSubmitGateOutcome
    poll_count: int = 0
    reason: Optional[str] = None


def check_first_submit_gate(
    coordinator,
    *,
    signal_dir: Optional[Path],
    poll_interval_sec: float = DEFAULT_POLL_INTERVAL_SEC,
    sleep_fn: Callable[[float], None] = time.sleep,
    max_polls: Optional[int] = None,
) -> FirstSubmitGateResult:
    """Check / honor the first-submit operator gate at SUBMISSION_PENDING.

    Behavior:
      - If coordinator.first_submit_gate_passed is already True, return
        ALREADY_PASSED immediately (one-shot per run).
      - If signal_dir is None or PAUSE_BEFORE_FIRST_SUBMIT is absent,
        latch the gate and return NOT_ARMED. The gate is now dead.
      - Otherwise, log "first-submission gate held; touch
        APPROVE_FIRST_SUBMIT to proceed or REJECT_FIRST_SUBMIT to abort"
        and poll every `poll_interval_sec` for either signal.
        - APPROVE: remove PAUSE flag (best effort), latch the gate,
                   return APPROVED. Caller proceeds with submit_flow.
        - REJECT:  dispatch FATAL_ERROR with reason
                   "first_submission_rejected" and return REJECTED.
                   Caller MUST NOT proceed with submit_flow.

    The poll loop is testable via injected `sleep_fn` (defaults to
    time.sleep) and `max_polls` (None for production = poll forever).

    Notes:
      - REJECT wins on both-present (fail-safe to no submit), matching
        the swap-decision operator-override convention.
      - The PAUSE flag removal is best-effort; if it fails, the gate is
        still latched (in-memory + persisted) so subsequent submits in
        this run pass through immediately.
    """
    from coordinator import Event, State

    if coordinator.first_submit_gate_passed:
        return FirstSubmitGateResult(FirstSubmitGateOutcome.ALREADY_PASSED)

    if coordinator.state != State.SUBMISSION_PENDING:
        raise RuntimeError(
            f"check_first_submit_gate must be called from SUBMISSION_PENDING; "
            f"got {coordinator.state.value!r}"
        )

    if signal_dir is None:
        coordinator.mark_first_submit_gate_passed()
        return FirstSubmitGateResult(FirstSubmitGateOutcome.NOT_ARMED,
                                     reason="signal_dir_none")

    sd = Path(signal_dir)
    pause_path = sd / PAUSE_BEFORE_FIRST_SUBMIT
    approve_path = sd / APPROVE_FIRST_SUBMIT
    reject_path = sd / REJECT_FIRST_SUBMIT

    if not pause_path.exists():
        coordinator.mark_first_submit_gate_passed()
        return FirstSubmitGateResult(FirstSubmitGateOutcome.NOT_ARMED,
                                     reason="pause_flag_absent")

    log.warning(
        "first-submission gate held; touch %s to proceed or %s to abort",
        approve_path, reject_path,
    )

    polls = 0
    while True:
        # Re-check on each iteration so a signal touched between polls
        # is honored. REJECT wins precedence on both-present.
        if reject_path.exists():
            coordinator.dispatch(
                Event.FATAL_ERROR, reason="first_submission_rejected",
            )
            return FirstSubmitGateResult(
                FirstSubmitGateOutcome.REJECTED,
                poll_count=polls,
                reason="first_submission_rejected",
            )
        if approve_path.exists():
            try:
                pause_path.unlink(missing_ok=True)
            except Exception as e:
                log.warning("failed to remove pause flag %s: %s",
                            pause_path, e)
            coordinator.mark_first_submit_gate_passed()
            return FirstSubmitGateResult(
                FirstSubmitGateOutcome.APPROVED,
                poll_count=polls,
                reason="operator_approve",
            )

        if max_polls is not None and polls >= max_polls:
            raise TimeoutError(
                f"first_submit_gate poll budget exhausted after {polls} polls"
            )

        polls += 1
        sleep_fn(poll_interval_sec)
