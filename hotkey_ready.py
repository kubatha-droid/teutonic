"""HOTKEY_READY signal handling for Teutonic-VIII (Step 16-bridge).

When the operator decides to submit a candidate, they drop a signal
file at signals/HOTKEY_READY containing one of:

  wallet:hotkey                 # default: pick highest-LCB alive candidate
  wallet:hotkey:candidate_id    # explicit candidate selection

The bridge resolves the wallet+hotkey to an ss58 via bittensor (or via
an injected resolver in tests), validates the candidate is submittable
(alive + not pending_reval), and runs the existing run_submit_flow path
to do the burn-check, sanitize, upload, and chain commit.

Composition with the first-submit gate (commit d32a908):

  First submission of a run:    BOTH gates must clear
                                  1. APPROVE_FIRST_SUBMIT     (gate A)
                                  2. HOTKEY_READY             (gate B)
  Subsequent submissions:        only HOTKEY_READY required
                                  (first_submit_gate_passed latch persists)

KEEP-vs-DELETE rules for the HOTKEY_READY signal file:

  Malformed input               KEEP (operator overwrites)
  Wallet/hotkey not on disk     KEEP
  Specified candidate id missing KEEP
  Specified candidate dead      KEEP
  Specified candidate submitted KEEP
  Specified candidate pending_reval KEEP
  Resolved hotkey burned in seen-set KEEP (operator picks different hotkey)
  Submission succeeded          DELETE
  Submission rejected by validator DELETE (hotkey now burned regardless)
  R2 unreachable / seen-set unknown KEEP (fail-closed via run_submit_flow)

Inert isolation:
  - Does NOT import train_v1.
  - Does NOT expose GATE_KEYS / ARCH_INVARIANTS.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable, Optional

log = logging.getLogger("hotkey_ready")


HOTKEY_READY_SIGNAL = "HOTKEY_READY"
DEFAULT_POLL_INTERVAL_SEC: float = 30.0


class HotkeyReadyOutcome(Enum):
    SUBMITTED = "submitted"             # signal consumed, submit succeeded
    REJECTED = "rejected"               # signal consumed, submit rejected
    NO_ALIVE_CANDIDATES = "no_alive_candidates"
    KEPT_MALFORMED = "kept_malformed"
    KEPT_WALLET_NOT_FOUND = "kept_wallet_not_found"
    KEPT_CANDIDATE_NOT_FOUND = "kept_candidate_not_found"
    KEPT_CANDIDATE_NOT_ALIVE = "kept_candidate_not_alive"
    KEPT_CANDIDATE_PENDING_REVAL = "kept_candidate_pending_reval"
    KEPT_HOTKEY_BURNED = "kept_hotkey_burned"
    KEPT_SANITIZE_FAILED = "kept_sanitize_failed"
    KEPT_SEEN_UNREACHABLE = "kept_seen_unreachable"


@dataclass
class HotkeyReadyResult:
    outcome: HotkeyReadyOutcome
    raw_signal_text: Optional[str] = None
    parsed_wallet: Optional[str] = None
    parsed_hotkey_name: Optional[str] = None
    parsed_candidate_id: Optional[str] = None
    resolved_ss58: Optional[str] = None
    selected_candidate_id: Optional[str] = None
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ParsedSignal:
    wallet: str
    hotkey_name: str
    candidate_id: Optional[str]


def parse_signal_text(raw: str) -> Optional[ParsedSignal]:
    """Parse 'wallet:hotkey' or 'wallet:hotkey:candidate_id'. Returns
    None on malformed input. Tolerant of trailing whitespace/newline."""
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        return None
    # maxsplit=2 so the candidate id (which contains colons in the
    # ISO8601 timestamp) is captured intact as the third field.
    parts = s.split(":", maxsplit=2)
    if len(parts) == 2:
        wallet, hotkey_name = parts
        cand = None
    elif len(parts) == 3:
        wallet, hotkey_name, cand = parts
        cand = cand.strip() or None
    else:
        return None
    wallet = wallet.strip()
    hotkey_name = hotkey_name.strip()
    if not wallet or not hotkey_name:
        return None
    return ParsedSignal(wallet=wallet, hotkey_name=hotkey_name,
                        candidate_id=cand)


# ---------------------------------------------------------------------------
# Default wallet -> ss58 resolver (bittensor)
# ---------------------------------------------------------------------------

def default_wallet_resolver(wallet: str, hotkey_name: str) -> Optional[str]:
    """Attempt to resolve wallet+hotkey to an ss58 via bittensor. Returns
    None if the wallet/hotkey isn't on disk (any exception)."""
    try:
        import bittensor as bt
        w = bt.Wallet(name=wallet, hotkey=hotkey_name)
        ss58 = w.hotkey.ss58_address
        if not ss58:
            return None
        return ss58
    except Exception as e:
        log.warning("wallet resolver failed for %s:%s: %s",
                    wallet, hotkey_name, e)
        return None


# ---------------------------------------------------------------------------
# Candidate selection
# ---------------------------------------------------------------------------

def select_candidate(
    pool, candidate_id: Optional[str],
) -> tuple[Optional[object], HotkeyReadyOutcome]:
    """Pick a candidate per the HOTKEY_READY rules.

    Returns (candidate_or_None, outcome). On (None, X), the caller
    should KEEP the signal file (operator-fixable error).
    """
    if candidate_id is not None:
        c = pool.get(candidate_id)
        if c is None:
            return None, HotkeyReadyOutcome.KEPT_CANDIDATE_NOT_FOUND
        if c.status != "alive":
            return None, HotkeyReadyOutcome.KEPT_CANDIDATE_NOT_ALIVE
        if c.pending_reval:
            return None, HotkeyReadyOutcome.KEPT_CANDIDATE_PENDING_REVAL
        return c, HotkeyReadyOutcome.SUBMITTED  # placeholder; caller refines

    best = pool.best_alive()
    if best is None:
        return None, HotkeyReadyOutcome.NO_ALIVE_CANDIDATES
    if best.pending_reval:
        return None, HotkeyReadyOutcome.KEPT_CANDIDATE_PENDING_REVAL
    return best, HotkeyReadyOutcome.SUBMITTED


# ---------------------------------------------------------------------------
# Main flow
# ---------------------------------------------------------------------------

def consume_hotkey_ready_signal(
    coordinator,
    *,
    pool,
    signal_dir: Path,
    read_seen_fn: Callable[[], Optional[set[str]]],
    submit_fn: Callable[[str, str, str, object], dict],
    sanitize_fn: Optional[Callable[[Path], None]] = None,
    wallet_resolver: Callable[[str, str], Optional[str]] = default_wallet_resolver,
    candidate_artifact_to_local_fn: Callable[[object], Optional[Path]] = None,
) -> HotkeyReadyResult:
    """Consume one HOTKEY_READY pulse (no polling). Caller drives the
    polling cadence externally; this function does one pass.

    Required: coordinator.state == SUBMISSION_PENDING. Driver brings us
    into this state when the bridge's "alive AND signal" pre-condition
    is met.

    Args:
        pool: CandidatePool.
        signal_dir: directory holding HOTKEY_READY (and the existing
            APPROVE/REJECT-FIRST-SUBMIT files for first_submit_gate
            composition; first_submit_gate is the caller's job).
        read_seen_fn: from submit_flow — returns the seen-set or None.
        submit_fn: (wallet_name, hotkey_name, resolved_ss58, candidate)
            -> {"success": bool, ...}. The wallet_name + hotkey_name
            come from the parsed HOTKEY_READY signal ("wallet:hotkey
            [:candidate_id]"); resolved_ss58 is the bittensor-resolved
            address; candidate is the CandidatePool entry. Production
            submit_fn uses wallet_name to call derive_coldkey_prefix()
            from submit_trained.py and build the HF repo path
            "<hf_user>/Teutonic-VIII-<coldkey_prefix>-<suffix>" that
            satisfies the validator's coldkey-prefix gate
            (validator.py:1875, locked commit a36e71d).
        sanitize_fn: forwarded to run_submit_flow.
        wallet_resolver: (wallet, hotkey_name) -> ss58 or None.
        candidate_artifact_to_local_fn: (candidate) -> local Path or
            None. Used by the driver to materialize a remote artifact
            locally before sanitize. None = artifact_path is already
            usable as a local path.
    """
    from coordinator import State
    from submit_flow import is_hotkey_burned

    if coordinator.state != State.SUBMISSION_PENDING:
        raise RuntimeError(
            f"consume_hotkey_ready_signal requires SUBMISSION_PENDING; "
            f"got {coordinator.state.value!r}"
        )

    sig_path = Path(signal_dir) / HOTKEY_READY_SIGNAL
    if not sig_path.exists():
        return HotkeyReadyResult(outcome=HotkeyReadyOutcome.NO_ALIVE_CANDIDATES,
                                 error="signal_absent")

    raw = sig_path.read_text()
    parsed = parse_signal_text(raw)
    if parsed is None:
        log.error("HOTKEY_READY malformed: %r — keeping signal", raw)
        return HotkeyReadyResult(
            outcome=HotkeyReadyOutcome.KEPT_MALFORMED,
            raw_signal_text=raw,
            error="malformed_signal_text",
        )

    # Resolve wallet -> ss58.
    ss58 = wallet_resolver(parsed.wallet, parsed.hotkey_name)
    if ss58 is None:
        log.error("HOTKEY_READY wallet/hotkey not found on disk: %s:%s",
                  parsed.wallet, parsed.hotkey_name)
        return HotkeyReadyResult(
            outcome=HotkeyReadyOutcome.KEPT_WALLET_NOT_FOUND,
            raw_signal_text=raw,
            parsed_wallet=parsed.wallet,
            parsed_hotkey_name=parsed.hotkey_name,
            parsed_candidate_id=parsed.candidate_id,
            error="wallet_not_found",
        )

    # Pick candidate.
    candidate, sel_outcome = select_candidate(pool, parsed.candidate_id)
    if candidate is None:
        log.error("HOTKEY_READY candidate selection failed: %s",
                  sel_outcome.value)
        return HotkeyReadyResult(
            outcome=sel_outcome,
            raw_signal_text=raw,
            parsed_wallet=parsed.wallet,
            parsed_hotkey_name=parsed.hotkey_name,
            parsed_candidate_id=parsed.candidate_id,
            resolved_ss58=ss58,
            error=sel_outcome.value,
        )

    # Seen-set check + burn detection. We do this BEFORE invoking the
    # full run_submit_flow because the burn outcome is "keep signal"
    # whereas run_submit_flow's burn outcome dispatches HOTKEY_BURNED
    # which transitions to TRAINING — which is fine, but we want to
    # KEEP the signal file so the operator can fix without re-typing
    # everything else. Run_submit_flow then re-checks (defense in
    # depth); a fresh hotkey at our gate must still pass run_submit_flow's.
    try:
        seen = read_seen_fn()
    except Exception as e:
        log.warning("seen read raised %s; treating as unreachable", e)
        seen = None
    if seen is None:
        log.error("seen-set unreachable; KEEPING signal pending operator retry")
        return HotkeyReadyResult(
            outcome=HotkeyReadyOutcome.KEPT_SEEN_UNREACHABLE,
            raw_signal_text=raw,
            parsed_wallet=parsed.wallet,
            parsed_hotkey_name=parsed.hotkey_name,
            parsed_candidate_id=parsed.candidate_id,
            resolved_ss58=ss58,
            selected_candidate_id=candidate.id,
            error="seen_set_unreachable",
        )
    burned, burn_reason = is_hotkey_burned(seen, ss58)
    if burned:
        log.error(
            "HOTKEY_READY hotkey %s (%s:%s) is burned (%s); KEEPING signal",
            ss58, parsed.wallet, parsed.hotkey_name, burn_reason,
        )
        return HotkeyReadyResult(
            outcome=HotkeyReadyOutcome.KEPT_HOTKEY_BURNED,
            raw_signal_text=raw,
            parsed_wallet=parsed.wallet,
            parsed_hotkey_name=parsed.hotkey_name,
            parsed_candidate_id=parsed.candidate_id,
            resolved_ss58=ss58,
            selected_candidate_id=candidate.id,
            error=burn_reason,
        )

    # Ready to submit. Resolve the local artifact path.
    if candidate_artifact_to_local_fn is None:
        local_artifact = Path(candidate.artifact_path)
    else:
        local_artifact = candidate_artifact_to_local_fn(candidate)
        if local_artifact is None:
            log.error("could not materialize local artifact for %s; KEEPING signal",
                      candidate.id)
            return HotkeyReadyResult(
                outcome=HotkeyReadyOutcome.KEPT_SANITIZE_FAILED,
                raw_signal_text=raw,
                parsed_wallet=parsed.wallet,
                parsed_hotkey_name=parsed.hotkey_name,
                parsed_candidate_id=parsed.candidate_id,
                resolved_ss58=ss58,
                selected_candidate_id=candidate.id,
                error="artifact_materialize_failed",
            )

    # Run the existing submit flow.
    from submit_flow import run_submit_flow
    submit_result = run_submit_flow(
        coordinator,
        hotkey=ss58,
        challenger_path=local_artifact,
        read_seen_fn=read_seen_fn,
        submit_fn=lambda: submit_fn(parsed.wallet, parsed.hotkey_name, ss58, candidate),
        sanitize_fn=sanitize_fn,
    )

    if submit_result.submit_succeeded:
        # Mark candidate submitted, delete signal.
        pool.mark_submitted(candidate.id)
        sig_path.unlink(missing_ok=True)
        return HotkeyReadyResult(
            outcome=HotkeyReadyOutcome.SUBMITTED,
            raw_signal_text=raw,
            parsed_wallet=parsed.wallet,
            parsed_hotkey_name=parsed.hotkey_name,
            parsed_candidate_id=parsed.candidate_id,
            resolved_ss58=ss58,
            selected_candidate_id=candidate.id,
        )

    # Submission rejected by validator (or sanitize-after-eval-fail
    # routed to FATAL_ERROR). For SUBMIT_REJECTED: burn the candidate +
    # delete the signal (the hotkey is now burned regardless). For
    # FATAL_ERROR: keep the signal — the caller's at TERMINAL_ERROR
    # anyway and the signal is moot.
    if submit_result.reason == "sanitize_after_eval_failed":
        return HotkeyReadyResult(
            outcome=HotkeyReadyOutcome.KEPT_SANITIZE_FAILED,
            raw_signal_text=raw,
            parsed_wallet=parsed.wallet,
            parsed_hotkey_name=parsed.hotkey_name,
            parsed_candidate_id=parsed.candidate_id,
            resolved_ss58=ss58,
            selected_candidate_id=candidate.id,
            error="sanitize_after_eval_failed",
        )

    pool.mark_submitted(candidate.id)
    sig_path.unlink(missing_ok=True)
    return HotkeyReadyResult(
        outcome=HotkeyReadyOutcome.REJECTED,
        raw_signal_text=raw,
        parsed_wallet=parsed.wallet,
        parsed_hotkey_name=parsed.hotkey_name,
        parsed_candidate_id=parsed.candidate_id,
        resolved_ss58=ss58,
        selected_candidate_id=candidate.id,
        error=submit_result.reason,
    )


def poll_for_hotkey_ready(
    signal_dir: Path,
    *,
    pool,
    poll_interval_sec: float = DEFAULT_POLL_INTERVAL_SEC,
    sleep_fn: Callable[[float], None] = time.sleep,
    max_polls: Optional[int] = None,
) -> bool:
    """Block until HOTKEY_READY exists AND pool has at least one
    submittable candidate (alive + not pending_reval). Returns True on
    success, raises TimeoutError when max_polls is exhausted (test
    escape; production max_polls=None polls forever).
    """
    sig_path = Path(signal_dir) / HOTKEY_READY_SIGNAL
    polls = 0
    while True:
        if sig_path.exists():
            best = pool.best_alive()
            if best is not None and not best.pending_reval:
                return True
        if max_polls is not None and polls >= max_polls:
            raise TimeoutError(
                f"poll_for_hotkey_ready exhausted after {polls} polls"
            )
        polls += 1
        sleep_fn(poll_interval_sec)
