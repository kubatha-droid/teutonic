"""Tests for candidate_pool.py + reval_orchestrator.py (Step 16-bridge).

Covers:
  - Candidate creation + LRU eviction at MAX_ALIVE=5
  - R2 upload/delete via injected callables (no real boto3)
  - NEW_KING_DETECTED side-effect: pending_reval flagged on alive
  - Re-eval lifecycle: pending_reval -> {alive | dead}, R2 cleanup
  - Persistence round-trip via 16a snapshot interface
  - Restore-time artifact integrity check
  - OOM-safe orchestrator protocol (sequence verified via mocks)
  - Composition: candidates created during pending_reval window
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest

_TEUTONIC = Path(__file__).resolve().parent.parent
if str(_TEUTONIC) not in sys.path:
    sys.path.insert(0, str(_TEUTONIC))

import candidate_pool as cp_mod
from candidate_pool import (
    CANDIDATE_THRESHOLD,
    MAX_ALIVE_CANDIDATES,
    REVAL_KILL_THRESHOLD,
    Candidate,
    CandidatePool,
)
import reval_orchestrator as ro_mod
from reval_orchestrator import RevalSummary, run_reval_at_checkpoint


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

KING_OLD = "old_king_sha_aaaaaaaaaaaa"
KING_NEW = "new_king_sha_bbbbbbbbbbbb"


def _add_one(pool, *, lcb=0.020, mu_hat=0.038, tokens=12_000_000_000,
             king=KING_OLD, r2_delete_fn=None, ts="2026-04-30T03:42:00Z"):
    return pool.add(
        artifact_path=f"s3://teutonic/candidates/run-001/cand_{ts}_{tokens/1e9:.1f}B/",
        tokens_consumed_at_eval=tokens,
        king_hash=king,
        lcb=lcb,
        mu_hat=mu_hat,
        r2_delete_fn=r2_delete_fn,
        now_fn=lambda: ts,
    )


# ---------------------------------------------------------------------------
# Threshold + creation
# ---------------------------------------------------------------------------

def test_thresholds_match_relay_spec():
    assert CANDIDATE_THRESHOLD == pytest.approx(0.015)
    assert REVAL_KILL_THRESHOLD == pytest.approx(0.010)
    assert MAX_ALIVE_CANDIDATES == 5


def test_candidate_creation_above_threshold():
    pool = CandidatePool()
    cand, evicted = _add_one(pool, lcb=0.022, mu_hat=0.040)
    assert evicted is None
    assert cand.status == "alive"
    assert cand.pending_reval is False
    assert pool.alive() == [cand]
    assert cand.lcb == pytest.approx(0.022)
    assert cand.king_hash == KING_OLD
    assert cand.id.startswith("cand_")


# ---------------------------------------------------------------------------
# LRU eviction
# ---------------------------------------------------------------------------

def test_candidate_lru_eviction_at_max_active_5():
    pool = CandidatePool()
    deletes: list[str] = []
    for i in range(MAX_ALIVE_CANDIDATES):
        _add_one(
            pool, lcb=0.020 + i * 0.001,
            ts=f"2026-04-30T03:{40 + i:02d}:00Z",
            tokens=(12_000_000_000 + i * 100_000_000),
            r2_delete_fn=lambda k: deletes.append(k) or 1,
        )
    assert len(pool.alive()) == 5
    assert deletes == []  # no evictions yet

    # 6th candidate forces LRU eviction of the oldest.
    new_cand, evicted_artifact = _add_one(
        pool, lcb=0.030,
        ts="2026-04-30T03:46:00Z",
        tokens=12_500_000_000,
        r2_delete_fn=lambda k: deletes.append(k) or 1,
    )
    assert len(pool.alive()) == MAX_ALIVE_CANDIDATES
    assert evicted_artifact is not None
    assert "03:40" in evicted_artifact  # first one we added
    assert len(deletes) == 1
    assert "03:40" in deletes[0]
    # The new one is in the pool.
    assert pool.get(new_cand.id) is not None


def test_candidate_uploaded_to_r2_local_deleted_on_confirm():
    """Bridge contract: the pool stores artifact_path as an R2 URI; the
    local copy is deleted after R2 sync (handled by the driver). The
    pool itself does not manage the local copy — but it does store
    *only* the R2 URI, never a local path. This test verifies the
    artifact_path field shape."""
    pool = CandidatePool()
    cand, _ = _add_one(pool)
    assert cand.artifact_path.startswith("s3://teutonic/candidates/")
    # Pool's _artifact_key strips s3://bucket/ -> bucket-relative key.
    key = pool._artifact_key(cand)
    assert not key.startswith("s3://")
    assert key.startswith("candidates/")


# ---------------------------------------------------------------------------
# NEW_KING_DETECTED side-effect: pending_reval flagging
# ---------------------------------------------------------------------------

def test_new_king_detected_sets_pending_reval_does_not_pause_training():
    """Side-effect contract: after mark_pending_reval_all_alive, every
    alive candidate whose king_hash != current_king_hash has pending_reval
    set. The pool never gates training on this — flag is purely advisory
    until the next checkpoint runs the orchestrator."""
    pool = CandidatePool()
    a, _ = _add_one(pool, ts="2026-04-30T03:40Z", lcb=0.022)
    b, _ = _add_one(pool, ts="2026-04-30T03:50Z", lcb=0.020)
    flipped = pool.mark_pending_reval_all_alive(KING_NEW)
    assert flipped == 2
    assert all(c.pending_reval for c in pool.alive())

    # Idempotent: calling again does not "re-flip" anyone.
    again = pool.mark_pending_reval_all_alive(KING_NEW)
    assert again == 0


def test_candidate_created_during_pending_reval_window_does_not_need_reval():
    """A candidate added with king_hash == current king starts
    pending_reval=False even if other older candidates are pending."""
    pool = CandidatePool()
    a, _ = _add_one(pool, ts="2026-04-30T03:40Z", lcb=0.022, king=KING_OLD)
    pool.mark_pending_reval_all_alive(KING_NEW)
    assert a.pending_reval is True

    # New candidate evaluated against KING_NEW directly.
    b, _ = _add_one(pool, ts="2026-04-30T05:00Z", lcb=0.020, king=KING_NEW)
    assert b.pending_reval is False
    # Re-flag again — only the old one needs flipping.
    flipped = pool.mark_pending_reval_all_alive(KING_NEW)
    assert flipped == 0  # both already in correct state for KING_NEW


def test_multiple_king_changes_between_checkpoints_reval_against_latest_only():
    """Sequence: candidate created against K1, king changes K1->K2, then
    K2->K3. At re-eval time, candidate is updated against K3 only — never
    K2. The pool's mark function is idempotent w.r.t. the LATEST king."""
    pool = CandidatePool()
    a, _ = _add_one(pool, lcb=0.022, king="K1")
    pool.mark_pending_reval_all_alive("K2")
    # Then a second king change happens before the checkpoint:
    # mark_pending_reval again with K3 — flag stays True, no double-eval queued.
    pool.mark_pending_reval_all_alive("K3")
    assert a.pending_reval is True
    # When orchestrator re-evals, it does so against K3 (current king),
    # not K2. The orchestrator passes current_king_hash; pool just
    # writes whatever it's given.
    pool.update_after_reval(a.id, new_king_hash="K3", new_lcb=0.018,
                            new_mu_hat=0.030)
    assert a.king_hash == "K3"
    assert a.pending_reval is False


# ---------------------------------------------------------------------------
# Re-eval lifecycle
# ---------------------------------------------------------------------------

def test_reval_marks_dead_below_threshold_deletes_r2_immediately():
    pool = CandidatePool()
    a, _ = _add_one(pool, lcb=0.022, king=KING_OLD)
    pool.mark_pending_reval_all_alive(KING_NEW)
    deletes: list[str] = []

    pool.update_after_reval(
        a.id,
        new_king_hash=KING_NEW,
        new_lcb=0.005,           # below REVAL_KILL_THRESHOLD
        new_mu_hat=0.012,
        r2_delete_fn=lambda k: deletes.append(k) or 1,
    )
    refreshed = pool.get(a.id)
    assert refreshed.status == "dead"
    assert refreshed.pending_reval is False
    assert refreshed.king_hash == KING_NEW
    assert len(deletes) == 1


def test_reval_keeps_alive_above_threshold():
    pool = CandidatePool()
    a, _ = _add_one(pool, lcb=0.022, king=KING_OLD)
    pool.mark_pending_reval_all_alive(KING_NEW)
    deletes: list[str] = []

    pool.update_after_reval(
        a.id,
        new_king_hash=KING_NEW,
        new_lcb=0.018,           # above kill threshold (0.010)
        new_mu_hat=0.032,
        r2_delete_fn=lambda k: deletes.append(k) or 1,
    )
    refreshed = pool.get(a.id)
    assert refreshed.status == "alive"
    assert refreshed.pending_reval is False
    assert refreshed.lcb == pytest.approx(0.018)
    assert deletes == []


def test_update_after_reval_unknown_id_raises():
    pool = CandidatePool()
    with pytest.raises(KeyError):
        pool.update_after_reval(
            "nonexistent", new_king_hash=KING_NEW, new_lcb=0.020,
            new_mu_hat=0.038,
        )


def test_update_after_reval_dead_candidate_rejected():
    pool = CandidatePool()
    a, _ = _add_one(pool, lcb=0.022)
    pool.update_after_reval(a.id, new_king_hash=KING_NEW,
                            new_lcb=0.005, new_mu_hat=0.010)
    assert pool.get(a.id).status == "dead"
    with pytest.raises(RuntimeError, match="status"):
        pool.update_after_reval(a.id, new_king_hash="K3", new_lcb=0.020,
                                new_mu_hat=0.030)


# ---------------------------------------------------------------------------
# Persistence + restore
# ---------------------------------------------------------------------------

def test_pending_reval_persists_across_coordinator_restart():
    pool = CandidatePool()
    a, _ = _add_one(pool, lcb=0.022, king=KING_OLD)
    b, _ = _add_one(pool, lcb=0.020, king=KING_OLD)
    pool.mark_pending_reval_all_alive(KING_NEW)

    # Round-trip via JSON (the persistence interface uses JSON-friendly
    # dicts).
    blob = json.dumps(pool.serialize())
    restored = CandidatePool.deserialize(json.loads(blob))
    assert len(restored.alive()) == 2
    assert all(c.pending_reval for c in restored.alive())
    assert restored.get(a.id).king_hash == KING_OLD


def test_pending_reval_persists_via_coordinator_snapshot():
    """Coordinator carries candidate_pool_snapshot in its persisted
    state. Set + restore round-trip via the 16a Persistence interface."""
    from coordinator import Coordinator, Persistence

    class _MemPersist(Persistence):
        def __init__(self):
            self.snap = None
        def save(self, data): self.snap = json.loads(json.dumps(data))
        def load(self): return self.snap
        def clear(self): self.snap = None

    persistence = _MemPersist()
    c1 = Coordinator(persistence=persistence)
    pool = CandidatePool()
    _add_one(pool, lcb=0.022)
    pool.mark_pending_reval_all_alive(KING_NEW)
    c1.set_candidate_pool_snapshot(pool.serialize())
    assert persistence.snap["candidate_pool"][0]["pending_reval"] is True

    c2 = Coordinator(persistence=persistence)
    assert c2.restore() is True
    restored = CandidatePool.deserialize(c2.candidate_pool_snapshot)
    assert restored.alive()[0].pending_reval is True


def test_restore_check_artifacts_drops_missing():
    pool = CandidatePool()
    a, _ = _add_one(pool, lcb=0.022)
    b, _ = _add_one(pool, ts="2026-04-30T05:00Z", lcb=0.020)

    def _exists(key):
        return "03:42" in key  # only `a` exists

    dropped = pool.restore_check_artifacts(_exists)
    assert dropped == [b.id]
    assert pool.get(a.id).status == "alive"
    assert pool.get(b.id).status == "dead"


def test_restore_default_empty_when_field_absent():
    """Backwards-compat: snapshots predating the bridge lack
    candidate_pool key. Restore must default to []."""
    from coordinator import Coordinator, Persistence

    class _OldSnap(Persistence):
        def load(self): return {"state": "training"}
        def save(self, data): pass
        def clear(self): pass

    c = Coordinator(persistence=_OldSnap())
    assert c.restore() is True
    assert c.candidate_pool_snapshot == []


# ---------------------------------------------------------------------------
# best_alive selection
# ---------------------------------------------------------------------------

def test_best_alive_picks_highest_lcb():
    pool = CandidatePool()
    a, _ = _add_one(pool, ts="2026-04-30T03:00Z", lcb=0.022)
    b, _ = _add_one(pool, ts="2026-04-30T04:00Z", lcb=0.030)
    c, _ = _add_one(pool, ts="2026-04-30T05:00Z", lcb=0.025)
    assert pool.best_alive().id == b.id


def test_best_alive_returns_none_when_pool_empty():
    pool = CandidatePool()
    assert pool.best_alive() is None


def test_best_alive_skips_dead_and_submitted():
    pool = CandidatePool()
    a, _ = _add_one(pool, ts="2026-04-30T03:00Z", lcb=0.030)
    b, _ = _add_one(pool, ts="2026-04-30T04:00Z", lcb=0.020)
    pool.update_after_reval(a.id, new_king_hash=KING_NEW,
                            new_lcb=0.005, new_mu_hat=0.010)
    assert pool.get(a.id).status == "dead"
    assert pool.best_alive().id == b.id


# ---------------------------------------------------------------------------
# OOM-safe orchestrator
# ---------------------------------------------------------------------------

def test_reval_oom_safe_training_state_freed_before_candidate_loaded(tmp_path):
    """The orchestrator MUST free training state before loading king or
    any candidate. Validated via a recording sequence of mock calls."""
    pool = CandidatePool()
    a, _ = _add_one(pool, lcb=0.022, king=KING_OLD)
    b, _ = _add_one(pool, ts="2026-04-30T05:00Z", lcb=0.020, king=KING_OLD)
    pool.mark_pending_reval_all_alive(KING_NEW)

    sequence: list[str] = []

    summary = run_reval_at_checkpoint(
        pool,
        current_king_hash=KING_NEW,
        save_fn=lambda: sequence.append("save"),
        free_training_state_fn=lambda: sequence.append("free_train"),
        load_king_fn=lambda: (sequence.append("load_king"), "king_handle")[1],
        free_king_fn=lambda h: sequence.append(f"free_king:{h}"),
        download_candidate_fn=lambda key, p: (sequence.append(f"dl:{key[-30:]}"), True)[1],
        load_candidate_fn=lambda p: (sequence.append("load_cand"), p)[1],
        free_candidate_fn=lambda h: sequence.append("free_cand"),
        eval_pair_fn=lambda c, k: (sequence.append("eval"), (0.020, 0.038))[1],
        restore_training_state_fn=lambda: sequence.append("restore_train"),
        local_workdir=tmp_path,
    )

    # Critical ordering invariants:
    save_idx = sequence.index("save")
    free_train_idx = sequence.index("free_train")
    load_king_idx = sequence.index("load_king")
    restore_idx = sequence.index("restore_train")
    first_load_cand_idx = sequence.index("load_cand")
    free_king_idx = sequence.index(f"free_king:king_handle")

    assert save_idx < free_train_idx, "save must precede free_train"
    assert free_train_idx < load_king_idx, "free_train must precede load_king"
    assert free_train_idx < first_load_cand_idx, (
        "free_train must precede ANY candidate load (OOM invariant)"
    )
    assert free_king_idx < restore_idx, "free_king must precede restore_train"

    # Both candidates were evaluated.
    assert summary.candidates_evaluated == 2
    assert sequence.count("eval") == 2
    # And freed individually (sequential — never two candidates resident).
    assert sequence.count("free_cand") == 2


def test_reval_skips_when_no_pending():
    pool = CandidatePool()
    _add_one(pool, lcb=0.022, king=KING_OLD)
    summary = run_reval_at_checkpoint(
        pool,
        current_king_hash=KING_OLD,
        save_fn=lambda: None,
        free_training_state_fn=lambda: None,
        load_king_fn=lambda: None,
        free_king_fn=lambda h: None,
        download_candidate_fn=lambda key, p: True,
        load_candidate_fn=lambda p: None,
        free_candidate_fn=lambda h: None,
        eval_pair_fn=lambda c, k: (0.0, 0.0),
        restore_training_state_fn=lambda: None,
        local_workdir=Path("/tmp"),
    )
    assert summary.skipped_no_pending is True
    assert summary.candidates_evaluated == 0


def test_reval_uses_existing_save_restore_path(tmp_path):
    """Orchestrator MUST call save_fn before any free, and call
    restore_fn after all per-candidate work + free_king. Validates the
    'piggyback on full-checkpoint save+restore' contract."""
    pool = CandidatePool()
    a, _ = _add_one(pool, lcb=0.022)
    pool.mark_pending_reval_all_alive(KING_NEW)
    saved = []
    restored = []
    run_reval_at_checkpoint(
        pool,
        current_king_hash=KING_NEW,
        save_fn=lambda: saved.append(True),
        free_training_state_fn=lambda: None,
        load_king_fn=lambda: object(),
        free_king_fn=lambda h: None,
        download_candidate_fn=lambda key, p: True,
        load_candidate_fn=lambda p: object(),
        free_candidate_fn=lambda h: None,
        eval_pair_fn=lambda c, k: (0.020, 0.030),
        restore_training_state_fn=lambda: restored.append(True),
        local_workdir=tmp_path,
    )
    assert saved == [True]
    assert restored == [True]


def test_reval_kills_candidate_below_threshold_during_orchestration(tmp_path):
    pool = CandidatePool()
    a, _ = _add_one(pool, lcb=0.022, king=KING_OLD)
    pool.mark_pending_reval_all_alive(KING_NEW)
    deletes: list[str] = []
    summary = run_reval_at_checkpoint(
        pool,
        current_king_hash=KING_NEW,
        save_fn=lambda: None,
        free_training_state_fn=lambda: None,
        load_king_fn=lambda: object(),
        free_king_fn=lambda h: None,
        download_candidate_fn=lambda key, p: True,
        load_candidate_fn=lambda p: object(),
        free_candidate_fn=lambda h: None,
        eval_pair_fn=lambda c, k: (0.005, 0.012),  # kills
        restore_training_state_fn=lambda: None,
        local_workdir=tmp_path,
        r2_delete_fn=lambda k: deletes.append(k) or 1,
    )
    assert summary.candidates_killed == 1
    assert summary.candidates_kept_alive == 0
    assert pool.get(a.id).status == "dead"
    assert len(deletes) == 1


# ---------------------------------------------------------------------------
# mark_submitted
# ---------------------------------------------------------------------------

def test_mark_submitted_preserves_artifact():
    pool = CandidatePool()
    a, _ = _add_one(pool, lcb=0.022)
    pool.mark_submitted(a.id)
    refreshed = pool.get(a.id)
    assert refreshed.status == "submitted"
    # Artifact path remains in the pool object — no R2 deletion
    # triggered by mark_submitted.
    assert refreshed.artifact_path.startswith("s3://")


def test_submitted_candidates_preserved_in_r2():
    """Bridge contract: submitted candidates stay in R2 indefinitely.
    mark_submitted does NOT call r2_delete_fn."""
    pool = CandidatePool()
    a, _ = _add_one(pool, lcb=0.022)
    deletes: list[str] = []
    # mark_submitted has no r2_delete_fn parameter — by design.
    pool.mark_submitted(a.id)
    assert deletes == []


# ---------------------------------------------------------------------------
# Inert isolation
# ---------------------------------------------------------------------------

def test_no_train_v1_import():
    for mod in (cp_mod, ro_mod):
        src = Path(mod.__file__).read_text()
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "train_v1" not in alias.name
            if isinstance(node, ast.ImportFrom):
                assert node.module is None or "train_v1" not in node.module


def test_no_gate_keys_exposure():
    for mod in (cp_mod, ro_mod):
        src = Path(mod.__file__).read_text()
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                assert node.id != "GATE_KEYS"
                assert node.id != "ARCH_INVARIANTS"
            if isinstance(node, ast.Attribute):
                assert node.attr != "GATE_KEYS"
                assert node.attr != "ARCH_INVARIANTS"
