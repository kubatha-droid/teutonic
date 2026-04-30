"""Submit flow for Teutonic-VIII (Step 16c).

Wires submit_trained.py's existing 16/16 sanitization gate into the FSM
state machine. Handles seen-set check (hotkey-already-burned-this-cycle
short-circuit) with FAIL-CLOSED semantics on R2 unreachable. Defense
in depth: submit-time sanitization runs regardless of eval-time
sanitization — never bypass.

----------------------------------------------------------------------------
Seen-set contract audit (validator source of truth)
----------------------------------------------------------------------------

  Property                Source citation         Verdict
  ----------------------  ----------------------  ----------------------
  R2 bucket               validator.py:65         os.environ["TEUTONIC_R2_BUCKET"]
                          (validator's own bucket, not Hippius DS public)

  Key path                validator.py:833        "state/seen_hotkeys.json"
                          (read), :1017 (write)

  Serialization format    validator.py:1017-1019  JSON: {
                                                    "hotkeys": [<sorted ss58>...],
                                                    "updated_at": <unix ts>
                                                  }

  Keying scheme           validator.py:835        hotkey ss58 ALONE.
                                                  No cycle id, no king sha.
                                                  Validator does:
                                                    self.seen = set(s.get("hotkeys", []))

  Clear semantics         validator.py:779        Initialized empty on construct.
                          validator.py:833-835    Loaded from R2 on State.load().
                                                  NEVER cleared on king coronation
                                                  (set_king does not touch self.seen;
                                                  reset_score_window resets the score
                                                  window only, not seen).
                                                  Cleared only on operator state
                                                  reset (delete the R2 key, fresh
                                                  validator boot).
                                                  Matches locked memory: "only on
                                                  validator state reset, not on
                                                  new king coronation".

  Auth requirements       validator.py:265-266    Validator's R2 client is
                                                  authenticated (R2_ACCESS_KEY +
                                                  R2_SECRET_KEY). Whether
                                                  state/seen_hotkeys.json is
                                                  publicly readable depends on the
                                                  R2 bucket's ACL — the validator
                                                  publishes dashboard.json publicly
                                                  via Hippius, and state files may
                                                  follow the same pattern. We
                                                  inject a read function so the
                                                  driver can configure auth as
                                                  appropriate (UNSIGNED public read
                                                  if available; authenticated R2
                                                  client otherwise).

----------------------------------------------------------------------------
Flow inside SUBMISSION_PENDING (per Step 16c spec)
----------------------------------------------------------------------------

  1. Precondition assert: state == SUBMISSION_PENDING.
  2. Read seen set from R2.
  3. R2 unreachable -> dispatch HOTKEY_BURNED with
     reason="seen_set_unreachable". Fail closed.
  4. Hotkey in seen -> dispatch HOTKEY_BURNED with
     reason="hotkey_in_seen_set". Cycle is over.
  5. Hotkey fresh -> re-run sanitization gate
     (submit_trained.assert_upload_safe on the artifact). Defense
     in depth: do not skip on the assumption that eval_gate already
     sanitized.
  6. Sanitization fail -> dispatch FATAL_ERROR -> TERMINAL_ERROR.
     This is an integrity bug (artifact passed eval-time sanitize
     but fails submit-time sanitize), not a routine fail.
  7. Sanitization pass -> dispatch SUBMIT_BUILD_DONE ->
     SUBMISSION_IN_FLIGHT, run submit (HF upload + chain commit),
     dispatch SUBMIT_SUCCESS / SUBMIT_REJECTED.

----------------------------------------------------------------------------
DESIGN CHOICE FLAGGED FOR REVIEW: HOTKEY_BURNED destination
----------------------------------------------------------------------------

The Step 16c spec says "If R2 unreachable -> SWAP_DECISION (fail-closed)"
and "If hotkey present in seen set -> SWAP_DECISION with hotkey_burned".

The 16a FSM table currently routes
(SUBMISSION_PENDING, HOTKEY_BURNED) -> TRAINING (not SWAP_DECISION).
The 16c spec also said "Coordinator's existing transition tests (304)
and eval_gate's tests (24) all continue to pass unchanged" — which
forbids modifying that table entry.

Resolution: implement HOTKEY_BURNED -> TRAINING per the existing
table. The fail-closed property is preserved (we do not submit). The
king watcher (16d) will independently fire NEW_KING_DETECTED if the
king has actually changed, taking us from TRAINING to SWAP_DECISION
through the legitimate path. The reason payload
("seen_set_unreachable" / "hotkey_in_seen_set" /
"restart_during_submit_uncertain") is recorded in coordinator history
for telemetry / forensics.

If you want HOTKEY_BURNED -> SWAP_DECISION instead, that's a separate
FSM-table change to land in a follow-up commit (and the existing
test_coordinator.py case for HOTKEY_BURNED from SUBMISSION_PENDING
would need to update its expected destination).

----------------------------------------------------------------------------
Restart-recovery for SUBMISSION_IN_FLIGHT crashes
----------------------------------------------------------------------------

If the coordinator crashes mid-submit (after we transition to
SUBMISSION_IN_FLIGHT but before SUBMIT_SUCCESS / SUBMIT_REJECTED is
dispatched), restore_submit_in_flight(coordinator, ...) handles the
recovery:

  - Re-read seen set.
  - Hotkey in seen -> validator already saw the submit; dispatch
    SUBMIT_SUCCESS synthetically -> AWAITING_VALIDATION.
  - Hotkey absent + R2 reachable -> ambiguous: validator hasn't
    processed it yet, but our local state is uncertain. Conservative
    choice is to BURN the hotkey (treat it as used) rather than risk
    double-submit. Dispatch HOTKEY_BURNED with
    reason="restart_during_submit_uncertain" -> TRAINING.
  - R2 unreachable -> wedged + surfaced. Raise SubmitWedgedError; the
    operator must manually recover. Do not guess.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Validator constant — verified against validator.py:833,1017
# ---------------------------------------------------------------------------

VALIDATOR_SEEN_KEY: str = "state/seen_hotkeys.json"


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class SubmitWedgedError(RuntimeError):
    """Raised when the submit flow cannot make a safe progress decision
    and must surface to the operator. The coordinator state is left
    untouched — caller decides whether to retry, manually intervene,
    or abort.
    """


# ---------------------------------------------------------------------------
# Seen-set helpers
# ---------------------------------------------------------------------------

def parse_seen_payload(raw: bytes | str | dict) -> Optional[set[str]]:
    """Parse a seen-set blob into a set of hotkey ss58 strings.

    Returns None on any unexpected schema (missing 'hotkeys', wrong
    types, malformed JSON). Caller treats None as 'unreachable / can't
    trust the contents'.

    Validator format (validator.py:1017-1019):
        {"hotkeys": [<sorted ss58 strings>...], "updated_at": <ts>}
    """
    import json
    try:
        if isinstance(raw, dict):
            data = raw
        elif isinstance(raw, (bytes, bytearray)):
            data = json.loads(raw.decode("utf-8"))
        else:
            data = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError, TypeError) as e:
        log.warning("seen-set parse failed: %s", e)
        return None
    if not isinstance(data, dict):
        return None
    hotkeys = data.get("hotkeys")
    if not isinstance(hotkeys, list):
        return None
    if not all(isinstance(h, str) for h in hotkeys):
        return None
    return set(hotkeys)


def is_hotkey_burned(
    seen_hotkeys: Optional[set[str]], hotkey: str,
) -> tuple[Optional[bool], str]:
    """Three-valued check.

    Returns:
        (None, "seen_set_unreachable") if seen_hotkeys is None.
        (True, "hotkey_in_seen_set")   if hotkey in seen_hotkeys.
        (False, "fresh")                otherwise.
    """
    if seen_hotkeys is None:
        return None, "seen_set_unreachable"
    if hotkey in seen_hotkeys:
        return True, "hotkey_in_seen_set"
    return False, "fresh"


# ---------------------------------------------------------------------------
# Submit-flow result
# ---------------------------------------------------------------------------

@dataclass
class SubmitResult:
    final_state_value: str
    reason: Optional[str]
    submit_succeeded: bool
    sanitization_passed: bool
    seen_set_outcome: str          # "fresh" | "hotkey_in_seen_set" | "seen_set_unreachable"
    payload: dict


# ---------------------------------------------------------------------------
# Main flow (called from SUBMISSION_PENDING)
# ---------------------------------------------------------------------------

def run_submit_flow(
    coordinator,
    *,
    hotkey: str,
    challenger_path: str | Path,
    read_seen_fn: Callable[[], Optional[set[str]]],
    submit_fn: Callable[[], dict],
    sanitize_fn: Optional[Callable[[Path], None]] = None,
) -> SubmitResult:
    """Execute the submit flow from the SUBMISSION_PENDING state.

    Args:
        coordinator: must be in SUBMISSION_PENDING.
        hotkey: the bittensor hotkey ss58 we're about to submit under.
        challenger_path: path to the staged, post-eval-sanitization
            artifact directory.
        read_seen_fn: zero-arg callable returning either a set of
            hotkey ss58 strings OR None (R2 unreachable / parse fail).
            Production callers wrap their R2 client; tests inject a
            stub that returns / raises as needed.
        submit_fn: zero-arg callable invoked AFTER state transitions
            to SUBMISSION_IN_FLIGHT. Returns a dict whose 'success' key
            controls SUBMIT_SUCCESS vs SUBMIT_REJECTED dispatch. Other
            keys are forwarded as event payload.
        sanitize_fn: optional override for the submit-time sanitization
            gate. Defaults to submit_trained.assert_upload_safe — the
            EXACT same gate the upload pipeline uses. Tests inject a
            stub that succeeds / fails on demand.
    """
    from coordinator import Event, State

    if coordinator.state != State.SUBMISSION_PENDING:
        raise RuntimeError(
            f"run_submit_flow requires SUBMISSION_PENDING; got "
            f"{coordinator.state.value!r}"
        )

    if sanitize_fn is None:
        from submit_trained import assert_upload_safe
        sanitize_fn = assert_upload_safe

    # Step 2 + 3: read seen set, fail-closed on unreachable.
    try:
        seen_hotkeys = read_seen_fn()
    except Exception as e:
        log.warning("seen-set read raised %s: %s; treating as unreachable",
                    type(e).__name__, e)
        seen_hotkeys = None

    burned, reason = is_hotkey_burned(seen_hotkeys, hotkey)
    if burned is None:
        # R2 unreachable — fail closed. Do NOT submit.
        coordinator.dispatch(Event.HOTKEY_BURNED,
                             hotkey=hotkey, reason=reason)
        return SubmitResult(
            final_state_value=coordinator.state.value,
            reason=reason,
            submit_succeeded=False,
            sanitization_passed=False,
            seen_set_outcome=reason,
            payload={"hotkey": hotkey, "reason": reason},
        )
    if burned:
        # Step 4: hotkey already used this cycle.
        coordinator.dispatch(Event.HOTKEY_BURNED,
                             hotkey=hotkey, reason=reason)
        return SubmitResult(
            final_state_value=coordinator.state.value,
            reason=reason,
            submit_succeeded=False,
            sanitization_passed=False,
            seen_set_outcome=reason,
            payload={"hotkey": hotkey, "reason": reason},
        )

    # Step 5: hotkey fresh -> re-run sanitization (defense in depth).
    try:
        sanitize_fn(Path(challenger_path))
        sanitization_ok = True
    except Exception as e:
        # Step 6: sanitization fail post-eval-pass = integrity bug.
        # Route to TERMINAL_ERROR via FATAL_ERROR. The artifact passed
        # eval but fails submit-time sanitize: something corrupted it
        # between eval and submit. Do not retry; surface to operator.
        log.error("submit-time sanitization FAILED on %s (%s: %s); "
                  "this should be unreachable post-eval — integrity bug",
                  challenger_path, type(e).__name__, e)
        coordinator.dispatch(Event.FATAL_ERROR,
                             reason="sanitize_after_eval_failed",
                             error=type(e).__name__,
                             message=str(e))
        return SubmitResult(
            final_state_value=coordinator.state.value,
            reason="sanitize_after_eval_failed",
            submit_succeeded=False,
            sanitization_passed=False,
            seen_set_outcome="fresh",
            payload={"hotkey": hotkey, "error": str(e)},
        )

    # Step 7: sanitization passed; transition to SUBMISSION_IN_FLIGHT
    # and invoke submit.
    coordinator.dispatch(Event.SUBMIT_BUILD_DONE, hotkey=hotkey)

    try:
        submit_result = submit_fn()
    except Exception as e:
        log.warning("submit_fn raised %s: %s; treating as SUBMIT_REJECTED",
                    type(e).__name__, e)
        submit_result = {"success": False, "error": type(e).__name__,
                         "message": str(e)}

    if submit_result.get("success"):
        coordinator.dispatch(Event.SUBMIT_SUCCESS, hotkey=hotkey,
                             **{k: v for k, v in submit_result.items()
                                if k != "success"})
        return SubmitResult(
            final_state_value=coordinator.state.value,
            reason=None,
            submit_succeeded=True,
            sanitization_passed=True,
            seen_set_outcome="fresh",
            payload={"hotkey": hotkey, **submit_result},
        )
    coordinator.dispatch(Event.SUBMIT_REJECTED, hotkey=hotkey,
                         **{k: v for k, v in submit_result.items()
                            if k != "success"})
    return SubmitResult(
        final_state_value=coordinator.state.value,
        reason=submit_result.get("reason") or submit_result.get("error"),
        submit_succeeded=False,
        sanitization_passed=True,
        seen_set_outcome="fresh",
        payload={"hotkey": hotkey, **submit_result},
    )


# ---------------------------------------------------------------------------
# Restart-recovery (called from SUBMISSION_IN_FLIGHT after restore)
# ---------------------------------------------------------------------------

def restore_submit_in_flight(
    coordinator,
    *,
    hotkey: str,
    read_seen_fn: Callable[[], Optional[set[str]]],
) -> SubmitResult:
    """Recover from a crash mid-submit.

    Coordinator must be in SUBMISSION_IN_FLIGHT (i.e., the persisted
    snapshot indicates we crashed between SUBMIT_BUILD_DONE and the
    SUBMIT_SUCCESS/SUBMIT_REJECTED dispatch).

    Three branches:
        - hotkey now in seen -> validator processed our submit before
          we crashed. Synthesize SUBMIT_SUCCESS.
        - hotkey absent + R2 reachable -> validator did not see it.
          Conservative: burn the hotkey (HOTKEY_BURNED with
          reason="restart_during_submit_uncertain") to avoid risk of
          double-submit if we ever re-use the hotkey. Better to skip
          a cycle than burn the validator's trust.
        - R2 unreachable -> wedged. Raise SubmitWedgedError; operator
          must manually decide. Do not guess.
    """
    from coordinator import Event, State

    if coordinator.state != State.SUBMISSION_IN_FLIGHT:
        raise RuntimeError(
            f"restore_submit_in_flight requires SUBMISSION_IN_FLIGHT; got "
            f"{coordinator.state.value!r}"
        )

    try:
        seen_hotkeys = read_seen_fn()
    except Exception as e:
        log.warning("restart-recovery seen read raised %s: %s",
                    type(e).__name__, e)
        seen_hotkeys = None

    if seen_hotkeys is None:
        raise SubmitWedgedError(
            "restart-recovery: cannot read seen set; coordinator state "
            "left at SUBMISSION_IN_FLIGHT pending operator decision. "
            "Do not guess — confirm whether the prior submit reached "
            "the validator before retrying."
        )

    if hotkey in seen_hotkeys:
        # Synthesized success — validator already processed.
        coordinator.dispatch(
            Event.SUBMIT_SUCCESS, hotkey=hotkey,
            recovery="synthesized_from_seen_set",
        )
        return SubmitResult(
            final_state_value=coordinator.state.value,
            reason=None,
            submit_succeeded=True,
            sanitization_passed=True,
            seen_set_outcome="hotkey_in_seen_set",
            payload={"hotkey": hotkey,
                     "recovery": "synthesized_from_seen_set"},
        )

    # Hotkey absent + R2 reachable. Conservative: burn it.
    coordinator.dispatch(
        Event.HOTKEY_BURNED, hotkey=hotkey,
        reason="restart_during_submit_uncertain",
    )
    return SubmitResult(
        final_state_value=coordinator.state.value,
        reason="restart_during_submit_uncertain",
        submit_succeeded=False,
        sanitization_passed=True,
        seen_set_outcome="fresh",
        payload={"hotkey": hotkey,
                 "reason": "restart_during_submit_uncertain"},
    )
