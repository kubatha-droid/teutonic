"""Tests for morning_review.py (Step 16-bridge)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TEUTONIC = Path(__file__).resolve().parent.parent
if str(_TEUTONIC) not in sys.path:
    sys.path.insert(0, str(_TEUTONIC))

from candidate_pool import CandidatePool
from morning_review import EventEntry, RunStatus, render_morning_review


def _add_alive(pool, *, ts="2026-04-30T03:42Z", lcb=0.022, king="K1",
               pending_reval=False):
    cand, _ = pool.add(
        artifact_path=f"s3://teutonic/candidates/run-001/cand_{ts}/",
        tokens_consumed_at_eval=12_000_000_000,
        king_hash=king,
        lcb=lcb,
        mu_hat=0.038,
        now_fn=lambda: ts,
    )
    if pending_reval:
        cand.pending_reval = True
    return cand


def test_morning_review_shows_pending_reval_with_explanation():
    pool = CandidatePool()
    a = _add_alive(pool, lcb=0.024, king="foo/bar-99")
    pool.mark_pending_reval_all_alive("xyz/abc-12")

    status = RunStatus(
        name="run-001",
        generated_at="2026-04-30 06:42 UTC",
        tokens_consumed=14_200_000_000,
        total_tokens=50_000_000_000,
        current_king_repo="xyz/abc-12",
        current_king_nll=2.34,
        current_king_accepted_at="03:47 UTC",
        next_checkpoint_estimate="12.5B tokens, est. 5 min",
    )
    out = render_morning_review(status, pool.candidates)
    assert "PENDING RE-EVAL" in out
    assert "now deposed" in out
    assert "xyz/abc-12" in out
    assert "wait for re-eval" in out


def test_morning_review_alive_candidate_shows_submit_instructions():
    pool = CandidatePool()
    cand = _add_alive(pool, lcb=0.022, king="xyz/abc-12")
    status = RunStatus(
        name="run-001",
        generated_at="2026-04-30 05:30 UTC",
        tokens_consumed=13_600_000_000,
        total_tokens=50_000_000_000,
        current_king_repo="xyz/abc-12",
        current_king_nll=2.34,
        current_king_accepted_at="03:47 UTC",
    )
    out = render_morning_review(status, pool.candidates)
    assert "HOTKEY_READY" in out
    assert "default" in out.lower()
    assert "explicit" in out.lower()
    assert cand.id in out


def test_morning_review_summary_counts():
    pool = CandidatePool()
    a = _add_alive(pool, ts="2026-04-30T03:00Z", lcb=0.022)
    b = _add_alive(pool, ts="2026-04-30T04:00Z", lcb=0.020)
    cc = _add_alive(pool, ts="2026-04-30T05:00Z", lcb=0.025)
    pool.update_after_reval(a.id, new_king_hash="K2",
                            new_lcb=0.005, new_mu_hat=0.012)
    pool.mark_submitted(b.id)

    status = RunStatus(
        name="run-001", generated_at="now",
        tokens_consumed=14_200_000_000, total_tokens=50_000_000_000,
        current_king_repo="K2", current_king_nll=2.34,
        current_king_accepted_at="03:47 UTC",
    )
    out = render_morning_review(status, pool.candidates)
    assert "Active candidates (1 alive)" in out
    assert "1 submitted" in out
    assert "1 dead" in out


def test_morning_review_no_alive_message():
    pool = CandidatePool()
    status = RunStatus(
        name="run-001", generated_at="now",
        tokens_consumed=1_000_000_000, total_tokens=50_000_000_000,
        current_king_repo="K1", current_king_nll=2.34,
        current_king_accepted_at="03:47 UTC",
    )
    out = render_morning_review(status, [])
    assert "No alive candidates" in out
    assert "Training continues" in out


def test_morning_review_recent_events_renders_in_caller_order():
    pool = CandidatePool()
    status = RunStatus(
        name="run-001", generated_at="now",
        tokens_consumed=1_000_000_000, total_tokens=50_000_000_000,
        current_king_repo="K1", current_king_nll=2.34,
        current_king_accepted_at="03:47 UTC",
    )
    events = [
        EventEntry("2026-04-30 03:47 UTC", "NEW KING — xyz/abc-12 (NLL 2.34)"),
        EventEntry("2026-04-30 04:01 UTC",
                   "full checkpoint @ 12.5B; re-evaluated 1 candidate"),
        EventEntry("2026-04-30 05:18 UTC",
                   "New candidate cand_05_18 (LCB=0.022 vs current king)"),
    ]
    out = render_morning_review(status, [], events=events)
    assert "## Recent events" in out
    # Order preserved.
    idx = [out.find("03:47"), out.find("04:01"), out.find("05:18")]
    assert idx == sorted(idx)
    assert all(i > 0 for i in idx)


def test_morning_review_progress_format():
    pool = CandidatePool()
    status = RunStatus(
        name="run-001", generated_at="now",
        tokens_consumed=14_200_000_000, total_tokens=50_000_000_000,
        current_king_repo="K1", current_king_nll=2.34,
        current_king_accepted_at="03:47 UTC",
    )
    out = render_morning_review(status, [])
    assert "14.2B / 50B (28.4%)" in out
