"""Tests for hotkey_ready.py (Step 16-bridge).

Covers:
  - Signal parsing: wallet:hotkey, wallet:hotkey:candidate_id, malformed
  - KEEP-vs-DELETE rules per relay
  - Composition with first-submit gate
  - Submission flow (success + reject)
  - run_completes_with_zero_submissions_when_no_signal_arrives
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_TEUTONIC = Path(__file__).resolve().parent.parent
if str(_TEUTONIC) not in sys.path:
    sys.path.insert(0, str(_TEUTONIC))

import torch
from safetensors.torch import save_file

from candidate_pool import CandidatePool
from hotkey_ready import (
    HOTKEY_READY_SIGNAL,
    HotkeyReadyOutcome,
    ParsedSignal,
    consume_hotkey_ready_signal,
    parse_signal_text,
    poll_for_hotkey_ready,
    select_candidate,
)


HOTKEY_OURS = "5HgDyvFUXW3NS46dQ45HiJvE3YUGPJt483xCy57qSCD9WZRa"
HOTKEY_OTHER = "5DhAqMpdYNWyHxdW64S23SeESabdHKFWXJph693obp8BNKsi"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _good_artifact(tmp_path: Path) -> Path:
    """Build a sanitization-passing artifact (config.json + safetensors
    with no forbidden keys). submit_trained.assert_upload_safe accepts."""
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "config.json").write_text(json.dumps({
        "model_type": "qwen3",
        "tie_word_embeddings": True,
    }))
    save_file(
        {"model.embed_tokens.weight": torch.zeros(2, 2)},
        str(stage / "model.safetensors"),
    )
    return stage


def _coordinator_at_submission_pending():
    from coordinator import Coordinator, Event, State
    c = Coordinator()
    c.dispatch(Event.INITIALIZED)
    c.dispatch(Event.EVAL_TRIGGER_FIRED)
    c.dispatch(Event.EVAL_STARTED)
    c.dispatch(Event.EVAL_PASSED)
    assert c.state == State.SUBMISSION_PENDING
    return c


def _add_alive(pool, *, ts="2026-04-30T03:42Z", lcb=0.022, king="K1"):
    cand, _ = pool.add(
        artifact_path="s3://teutonic/candidates/run-001/sample/",
        tokens_consumed_at_eval=12_000_000_000,
        king_hash=king,
        lcb=lcb,
        mu_hat=0.038,
        now_fn=lambda: ts,
    )
    return cand


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def test_hotkey_ready_signal_format_wallet_colon_hotkey():
    p = parse_signal_text("subnet3:subnet3@5")
    assert p == ParsedSignal(wallet="subnet3", hotkey_name="subnet3@5",
                             candidate_id=None)


def test_hotkey_ready_signal_format_with_candidate_id():
    """Candidate ids contain colons (ISO8601 HH:MM:SS in the timestamp).
    Parser uses split(':', maxsplit=2) so the third field captures the
    full id intact."""
    p = parse_signal_text("subnet3:subnet3@5:cand_2026-04-30T03:42:00Z_12.4B")
    assert p == ParsedSignal(
        wallet="subnet3",
        hotkey_name="subnet3@5",
        candidate_id="cand_2026-04-30T03:42:00Z_12.4B",
    )


def test_hotkey_ready_signal_format_compact_candidate_id():
    """Candidate ids without colons also parse cleanly."""
    p = parse_signal_text("subnet3:subnet3@5:cand_2026-04-30T0342_12.4B")
    assert p is not None
    assert p.candidate_id == "cand_2026-04-30T0342_12.4B"


def test_hotkey_ready_signal_invalid_format_logs_error(tmp_path, caplog):
    """Malformed input produces KEPT_MALFORMED outcome. The signal file
    is NOT deleted (operator overwrites with corrected value)."""
    sig_dir = tmp_path / "signals"; sig_dir.mkdir()
    sig_path = sig_dir / HOTKEY_READY_SIGNAL
    sig_path.write_text("no_colons_here")

    pool = CandidatePool()
    _add_alive(pool, lcb=0.022)
    c = _coordinator_at_submission_pending()

    res = consume_hotkey_ready_signal(
        c, pool=pool, signal_dir=sig_dir,
        read_seen_fn=lambda: set(),
        submit_fn=lambda w, hk, ss58, cand: {"success": True},
    )
    assert res.outcome == HotkeyReadyOutcome.KEPT_MALFORMED
    assert sig_path.exists()  # KEPT, not deleted


def test_hotkey_ready_with_explicit_candidate_id(tmp_path):
    sig_dir = tmp_path / "signals"; sig_dir.mkdir()
    pool = CandidatePool()
    cand = _add_alive(pool, lcb=0.022)
    sig_path = sig_dir / HOTKEY_READY_SIGNAL
    sig_path.write_text(f"subnet3:subnet3@5:{cand.id}")

    artifact = _good_artifact(tmp_path)
    submit_calls = []
    c = _coordinator_at_submission_pending()
    c.mark_first_submit_gate_passed()  # gate already cleared earlier
    res = consume_hotkey_ready_signal(
        c, pool=pool, signal_dir=sig_dir,
        read_seen_fn=lambda: set(),
        submit_fn=lambda w, hk, ss58, cand: (
            submit_calls.append((w, hk, ss58, cand.id)),
            {"success": True})[1],
        wallet_resolver=lambda w, h: HOTKEY_OURS,
        candidate_artifact_to_local_fn=lambda c: artifact,
    )
    assert res.outcome == HotkeyReadyOutcome.SUBMITTED
    assert res.selected_candidate_id == cand.id
    # Wallet + hotkey-name plumbed through from the parsed HOTKEY_READY
    # signal text "subnet3:subnet3@5:<cand_id>" to submit_fn so production
    # can derive coldkey_prefix from wallet_name (validator gate, a36e71d).
    assert submit_calls == [("subnet3", "subnet3@5", HOTKEY_OURS, cand.id)]
    assert not sig_path.exists()  # deleted on success
    assert pool.get(cand.id).status == "submitted"


def test_hotkey_ready_without_candidate_id_picks_highest_lcb(tmp_path):
    sig_dir = tmp_path / "signals"; sig_dir.mkdir()
    pool = CandidatePool()
    a = _add_alive(pool, ts="2026-04-30T03:00Z", lcb=0.020)
    b = _add_alive(pool, ts="2026-04-30T04:00Z", lcb=0.030)  # winner
    cc = _add_alive(pool, ts="2026-04-30T05:00Z", lcb=0.025)

    (sig_dir / HOTKEY_READY_SIGNAL).write_text("subnet3:subnet3@5")
    artifact = _good_artifact(tmp_path)
    coord = _coordinator_at_submission_pending()
    coord.mark_first_submit_gate_passed()
    res = consume_hotkey_ready_signal(
        coord, pool=pool, signal_dir=sig_dir,
        read_seen_fn=lambda: set(),
        submit_fn=lambda w, hk, ss58, cand: {"success": True},
        wallet_resolver=lambda w, h: HOTKEY_OURS,
        candidate_artifact_to_local_fn=lambda c: artifact,
    )
    assert res.selected_candidate_id == b.id
    assert res.outcome == HotkeyReadyOutcome.SUBMITTED


def test_hotkey_ready_with_burned_hotkey_keeps_signal(tmp_path):
    sig_dir = tmp_path / "signals"; sig_dir.mkdir()
    pool = CandidatePool()
    cand = _add_alive(pool, lcb=0.022)
    sig_path = sig_dir / HOTKEY_READY_SIGNAL
    sig_path.write_text("subnet3:subnet3@5")

    coord = _coordinator_at_submission_pending()
    res = consume_hotkey_ready_signal(
        coord, pool=pool, signal_dir=sig_dir,
        read_seen_fn=lambda: {HOTKEY_OURS, HOTKEY_OTHER},  # ours is burned
        submit_fn=lambda w, hk, ss58, c: {"success": True},
        wallet_resolver=lambda w, h: HOTKEY_OURS,
    )
    assert res.outcome == HotkeyReadyOutcome.KEPT_HOTKEY_BURNED
    assert sig_path.exists()


def test_hotkey_ready_refuses_pending_reval_candidate_keeps_signal(tmp_path):
    sig_dir = tmp_path / "signals"; sig_dir.mkdir()
    pool = CandidatePool()
    cand = _add_alive(pool, lcb=0.022, king="K1")
    pool.mark_pending_reval_all_alive("K2")
    sig_path = sig_dir / HOTKEY_READY_SIGNAL
    sig_path.write_text(f"subnet3:subnet3@5:{cand.id}")

    coord = _coordinator_at_submission_pending()
    res = consume_hotkey_ready_signal(
        coord, pool=pool, signal_dir=sig_dir,
        read_seen_fn=lambda: set(),
        submit_fn=lambda w, hk, ss58, c: {"success": True},
        wallet_resolver=lambda w, h: HOTKEY_OURS,
    )
    assert res.outcome == HotkeyReadyOutcome.KEPT_CANDIDATE_PENDING_REVAL
    assert sig_path.exists()


def test_hotkey_ready_refuses_dead_candidate_keeps_signal(tmp_path):
    sig_dir = tmp_path / "signals"; sig_dir.mkdir()
    pool = CandidatePool()
    cand = _add_alive(pool, lcb=0.022)
    pool.update_after_reval(cand.id, new_king_hash="K2",
                            new_lcb=0.005, new_mu_hat=0.010)
    assert pool.get(cand.id).status == "dead"
    sig_path = sig_dir / HOTKEY_READY_SIGNAL
    sig_path.write_text(f"subnet3:subnet3@5:{cand.id}")

    coord = _coordinator_at_submission_pending()
    res = consume_hotkey_ready_signal(
        coord, pool=pool, signal_dir=sig_dir,
        read_seen_fn=lambda: set(),
        submit_fn=lambda w, hk, ss58, c: {"success": True},
        wallet_resolver=lambda w, h: HOTKEY_OURS,
    )
    assert res.outcome == HotkeyReadyOutcome.KEPT_CANDIDATE_NOT_ALIVE
    assert sig_path.exists()


def test_hotkey_ready_refuses_unknown_candidate_id_keeps_signal(tmp_path):
    sig_dir = tmp_path / "signals"; sig_dir.mkdir()
    pool = CandidatePool()
    _add_alive(pool, lcb=0.022)
    sig_path = sig_dir / HOTKEY_READY_SIGNAL
    sig_path.write_text("subnet3:subnet3@5:cand_does_not_exist")

    coord = _coordinator_at_submission_pending()
    res = consume_hotkey_ready_signal(
        coord, pool=pool, signal_dir=sig_dir,
        read_seen_fn=lambda: set(),
        submit_fn=lambda w, hk, ss58, c: {"success": True},
        wallet_resolver=lambda w, h: HOTKEY_OURS,
    )
    assert res.outcome == HotkeyReadyOutcome.KEPT_CANDIDATE_NOT_FOUND
    assert sig_path.exists()


def test_hotkey_ready_wallet_not_found_keeps_signal(tmp_path):
    sig_dir = tmp_path / "signals"; sig_dir.mkdir()
    pool = CandidatePool()
    _add_alive(pool, lcb=0.022)
    sig_path = sig_dir / HOTKEY_READY_SIGNAL
    sig_path.write_text("nonexistent_wallet:hk")

    coord = _coordinator_at_submission_pending()
    res = consume_hotkey_ready_signal(
        coord, pool=pool, signal_dir=sig_dir,
        read_seen_fn=lambda: set(),
        submit_fn=lambda w, hk, ss58, c: {"success": True},
        wallet_resolver=lambda w, h: None,  # not found
    )
    assert res.outcome == HotkeyReadyOutcome.KEPT_WALLET_NOT_FOUND
    assert sig_path.exists()


def test_hotkey_ready_seen_unreachable_keeps_signal(tmp_path):
    sig_dir = tmp_path / "signals"; sig_dir.mkdir()
    pool = CandidatePool()
    _add_alive(pool, lcb=0.022)
    sig_path = sig_dir / HOTKEY_READY_SIGNAL
    sig_path.write_text("subnet3:subnet3@5")

    coord = _coordinator_at_submission_pending()
    res = consume_hotkey_ready_signal(
        coord, pool=pool, signal_dir=sig_dir,
        read_seen_fn=lambda: None,                     # unreachable
        submit_fn=lambda w, hk, ss58, c: {"success": True},
        wallet_resolver=lambda w, h: HOTKEY_OURS,
    )
    assert res.outcome == HotkeyReadyOutcome.KEPT_SEEN_UNREACHABLE
    assert sig_path.exists()


def test_signal_file_deleted_after_successful_submission(tmp_path):
    sig_dir = tmp_path / "signals"; sig_dir.mkdir()
    pool = CandidatePool()
    cand = _add_alive(pool, lcb=0.022)
    sig_path = sig_dir / HOTKEY_READY_SIGNAL
    sig_path.write_text("subnet3:subnet3@5")
    artifact = _good_artifact(tmp_path)

    coord = _coordinator_at_submission_pending()
    coord.mark_first_submit_gate_passed()
    consume_hotkey_ready_signal(
        coord, pool=pool, signal_dir=sig_dir,
        read_seen_fn=lambda: set(),
        submit_fn=lambda w, hk, ss58, c: {"success": True},
        wallet_resolver=lambda w, h: HOTKEY_OURS,
        candidate_artifact_to_local_fn=lambda c: artifact,
    )
    assert not sig_path.exists()


def test_signal_file_deleted_after_rejected_submission(tmp_path):
    """Validator rejection burns the hotkey regardless — delete the
    signal so the operator's next attempt is a fresh decision."""
    sig_dir = tmp_path / "signals"; sig_dir.mkdir()
    pool = CandidatePool()
    cand = _add_alive(pool, lcb=0.022)
    sig_path = sig_dir / HOTKEY_READY_SIGNAL
    sig_path.write_text("subnet3:subnet3@5")
    artifact = _good_artifact(tmp_path)

    coord = _coordinator_at_submission_pending()
    coord.mark_first_submit_gate_passed()
    res = consume_hotkey_ready_signal(
        coord, pool=pool, signal_dir=sig_dir,
        read_seen_fn=lambda: set(),
        submit_fn=lambda w, hk, ss58, c: {"success": False, "error": "validator_rejected"},
        wallet_resolver=lambda w, h: HOTKEY_OURS,
        candidate_artifact_to_local_fn=lambda c: artifact,
    )
    assert res.outcome == HotkeyReadyOutcome.REJECTED
    assert not sig_path.exists()
    assert pool.get(cand.id).status == "submitted"  # burned regardless


# ---------------------------------------------------------------------------
# Composition with first-submit gate
# ---------------------------------------------------------------------------

def test_first_submit_gate_composes_with_hotkey_ready(tmp_path):
    """First submission requires BOTH gates. Subsequent only HOTKEY_READY.
    Drives both gates in the right order:
      1. PAUSE_BEFORE_FIRST_SUBMIT armed -> first_submit gate engages
      2. APPROVE_FIRST_SUBMIT touched -> latches gate
      3. HOTKEY_READY signal -> consume submits the candidate
    """
    from operator_gates import (
        check_first_submit_gate,
        APPROVE_FIRST_SUBMIT,
        FirstSubmitGateOutcome,
        PAUSE_BEFORE_FIRST_SUBMIT,
    )
    sig_dir = tmp_path / "signals"; sig_dir.mkdir()
    (sig_dir / PAUSE_BEFORE_FIRST_SUBMIT).write_text("armed")
    (sig_dir / APPROVE_FIRST_SUBMIT).write_text("ok")  # operator already cleared

    pool = CandidatePool()
    cand = _add_alive(pool, lcb=0.022)
    artifact = _good_artifact(tmp_path)

    coord = _coordinator_at_submission_pending()
    assert coord.first_submit_gate_passed is False

    # 1) Clear gate A.
    g = check_first_submit_gate(coord, signal_dir=sig_dir, sleep_fn=lambda s: None)
    assert g.outcome == FirstSubmitGateOutcome.APPROVED
    assert coord.first_submit_gate_passed is True

    # 2) Drop HOTKEY_READY and consume.
    (sig_dir / HOTKEY_READY_SIGNAL).write_text(f"subnet3:subnet3@5:{cand.id}")
    res = consume_hotkey_ready_signal(
        coord, pool=pool, signal_dir=sig_dir,
        read_seen_fn=lambda: set(),
        submit_fn=lambda w, hk, ss58, c: {"success": True},
        wallet_resolver=lambda w, h: HOTKEY_OURS,
        candidate_artifact_to_local_fn=lambda c: artifact,
    )
    assert res.outcome == HotkeyReadyOutcome.SUBMITTED


def test_run_completes_with_zero_submissions_when_no_signal_arrives(tmp_path):
    """No HOTKEY_READY ever arrives -> consume_hotkey_ready_signal
    returns NO_ALIVE_CANDIDATES with error=signal_absent. Coordinator
    state unchanged. This is a valid run outcome (operator gate is
    'no-op', training continues until budget exhausted)."""
    sig_dir = tmp_path / "signals"; sig_dir.mkdir()
    pool = CandidatePool()
    _add_alive(pool, lcb=0.022)

    coord = _coordinator_at_submission_pending()
    res = consume_hotkey_ready_signal(
        coord, pool=pool, signal_dir=sig_dir,
        read_seen_fn=lambda: set(),
        submit_fn=lambda w, hk, ss58, c: {"success": True},
        wallet_resolver=lambda w, h: HOTKEY_OURS,
    )
    assert res.outcome == HotkeyReadyOutcome.NO_ALIVE_CANDIDATES
    assert res.error == "signal_absent"


# ---------------------------------------------------------------------------
# Polling helper
# ---------------------------------------------------------------------------

def test_poll_for_hotkey_ready_blocks_until_both_conditions_met(tmp_path):
    sig_dir = tmp_path / "signals"; sig_dir.mkdir()
    sig_path = sig_dir / HOTKEY_READY_SIGNAL
    pool = CandidatePool()

    sleeps: list[float] = []
    def _on_third(s):
        sleeps.append(s)
        if len(sleeps) == 3:
            _add_alive(pool, lcb=0.022)
        if len(sleeps) == 5:
            sig_path.write_text("subnet3:hk")

    ok = poll_for_hotkey_ready(
        sig_dir, pool=pool,
        poll_interval_sec=1.0, sleep_fn=_on_third,
    )
    assert ok is True
    assert len(sleeps) == 5


def test_poll_for_hotkey_ready_max_polls_raises(tmp_path):
    sig_dir = tmp_path / "signals"; sig_dir.mkdir()
    pool = CandidatePool()
    with pytest.raises(TimeoutError, match="exhausted"):
        poll_for_hotkey_ready(
            sig_dir, pool=pool,
            poll_interval_sec=1.0,
            sleep_fn=lambda s: None,
            max_polls=3,
        )


def test_poll_for_hotkey_ready_skips_when_only_pending_reval_alive(tmp_path):
    """Signal exists but the only alive candidate is pending_reval -> keep
    polling (operator's signal is moot until re-eval clears or another
    candidate enters)."""
    sig_dir = tmp_path / "signals"; sig_dir.mkdir()
    (sig_dir / HOTKEY_READY_SIGNAL).write_text("subnet3:hk")
    pool = CandidatePool()
    _add_alive(pool, lcb=0.022, king="K1")
    pool.mark_pending_reval_all_alive("K2")

    with pytest.raises(TimeoutError):
        poll_for_hotkey_ready(
            sig_dir, pool=pool,
            poll_interval_sec=1.0, sleep_fn=lambda s: None,
            max_polls=3,
        )
