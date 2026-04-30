"""Driver-level integration tests (Step 17).

Exercises driver.py with mocked transport, watchers, save/restore
callables, and a faked training loop. Confirms the wiring contract:

  - startup constructs all subsystems, restores state, starts uploader
  - handle_eval_cadence routes EVAL_PASSED vs EVAL_STOCKPILED based on
    HOTKEY_READY presence
  - handle_full_checkpoint runs reval_orchestrator iff candidates have
    pending_reval AND we know the current king
  - handle_submission_pending composes first-submit gate + hotkey-ready
  - shutdown drains uploader + stops watchers + transitions coordinator
  - 10-step mock training loop exercises the integration end-to-end
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

_TEUTONIC = Path(__file__).resolve().parent.parent
if str(_TEUTONIC) not in sys.path:
    sys.path.insert(0, str(_TEUTONIC))

import driver as driver_mod
from candidate_pool import CandidatePool
from coordinator import Coordinator, Event, Persistence, State
from driver import (
    HEARTBEAT_FILE,
    MORNING_REVIEW_FILE,
    REQUEST_STOP_SIGNAL,
    RunContext,
    handle_eval_cadence,
    handle_full_checkpoint,
    handle_submission_pending,
    shutdown,
    startup,
    update_morning_review,
    write_heartbeat,
)
from hotkey_ready import HOTKEY_READY_SIGNAL
from operator_gates import (
    APPROVE_FIRST_SUBMIT,
    PAUSE_BEFORE_FIRST_SUBMIT,
)
from r2_background_uploader import UploadPriority


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------

class _MemPersist(Persistence):
    def __init__(self): self.snap = None
    def save(self, data): self.snap = json.loads(json.dumps(data))
    def load(self): return self.snap
    def clear(self): self.snap = None


class _FakeTransport:
    """Mocks R2Uploader's relevant API surface for the uploader."""
    def __init__(self):
        self.sync_file_calls = []
        self.sync_dir_calls = []
        self.default_success = True
    def sync_file(self, lp, k):
        self.sync_file_calls.append((str(lp), k))
        return self.default_success
    def sync_dir(self, ld, kp):
        self.sync_dir_calls.append((str(ld), kp))
        return (1, 0) if self.default_success else (0, 1)


def _good_artifact_dir(tmp_path: Path, name: str = "stage") -> Path:
    """Build a sanitization-passing artifact dir. config + a real
    safetensors with tied embed_tokens. Mirrors the helper used in
    test_hotkey_ready (which exercises the same submit_flow path)."""
    import torch
    from safetensors.torch import save_file
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({
        "model_type": "qwen3", "tie_word_embeddings": True,
    }))
    save_file(
        {"model.embed_tokens.weight": torch.zeros(2, 2)},
        str(d / "model.safetensors"),
    )
    return d


def _ctx_for_test(tmp_path: Path) -> RunContext:
    """Boilerplate RunContext for driver tests."""
    transport = _FakeTransport()
    ctx = startup(
        run_dir=tmp_path / "run",
        run_name="test-run",
        signal_dir=tmp_path / "signals",
        persistence=_MemPersist(),
        r2_transport=transport,
        watchers=None,
        full_every_tokens=250_000_000,
        submission_every_tokens=500_000_000,
        total_tokens=50_000_000_000,
    )
    ctx._transport = transport       # stash for tests
    ctx.current_king_repo = "test/king-1"
    ctx.current_king_hash = "K1"
    ctx.current_king_nll = 2.30
    ctx.current_king_accepted_at = "2026-04-30 03:47 UTC"
    ctx.tokens_consumed = 1_000_000_000
    return ctx


# ---------------------------------------------------------------------------
# startup / shutdown
# ---------------------------------------------------------------------------

def test_startup_constructs_all_subsystems_fresh(tmp_path):
    ctx = _ctx_for_test(tmp_path)
    assert ctx.coordinator.state == State.TRAINING
    assert ctx.pool.candidates == []
    assert ctx.uploader._worker is not None
    assert ctx.signal_dir.exists()
    shutdown(ctx, timeout_s=2.0)


def test_startup_restores_coordinator_and_pool_from_snapshot(tmp_path):
    """Crash-recovery scenario: phase-1 process is interrupted mid-run
    (no graceful shutdown — that would clear the snapshot per the
    coordinator's STOPPED-clears contract). Phase-2 startup picks up
    the persisted state."""
    persistence = _MemPersist()

    # Phase 1: run, then simulate crash (stop uploader cleanly but
    # do NOT call driver.shutdown() — coordinator stays in TRAINING,
    # snapshot survives).
    transport = _FakeTransport()
    ctx1 = startup(
        run_dir=tmp_path / "r1", run_name="t",
        signal_dir=tmp_path / "sig",
        persistence=persistence, r2_transport=transport,
        full_every_tokens=250_000_000,
        submission_every_tokens=500_000_000,
        total_tokens=50_000_000_000,
    )
    cand, _ = ctx1.pool.add(
        artifact_path="s3://bucket/cand-1/",
        tokens_consumed_at_eval=12_000_000_000,
        king_hash="K1", lcb=0.022, mu_hat=0.038,
    )
    ctx1.coordinator.set_candidate_pool_snapshot(ctx1.pool.serialize())
    # CRASH: stop uploader thread but skip coordinator shutdown.
    ctx1.uploader.stop(timeout_s=1.0)

    # Phase 2: fresh process, same persistence.
    transport2 = _FakeTransport()
    ctx2 = startup(
        run_dir=tmp_path / "r1", run_name="t",
        signal_dir=tmp_path / "sig",
        persistence=persistence, r2_transport=transport2,
        full_every_tokens=250_000_000,
        submission_every_tokens=500_000_000,
        total_tokens=50_000_000_000,
    )
    assert len(ctx2.pool.alive()) == 1
    assert ctx2.pool.alive()[0].id == cand.id
    shutdown(ctx2, timeout_s=2.0)


def test_clean_shutdown_clears_snapshot_for_fresh_start(tmp_path):
    """Counterpart to crash-recovery: graceful shutdown clears the
    snapshot (coordinator.dispatch on STOPPED). Next launch starts
    fresh rather than resuming a finished run. This is the locked
    contract from 16a."""
    persistence = _MemPersist()
    transport = _FakeTransport()
    ctx = startup(
        run_dir=tmp_path / "r", run_name="t",
        signal_dir=tmp_path / "sig",
        persistence=persistence, r2_transport=transport,
        full_every_tokens=250_000_000,
        submission_every_tokens=500_000_000,
        total_tokens=50_000_000_000,
    )
    ctx.pool.add(
        artifact_path="s3://b/c/",
        tokens_consumed_at_eval=12_000_000_000,
        king_hash="K1", lcb=0.022, mu_hat=0.038,
    )
    ctx.coordinator.set_candidate_pool_snapshot(ctx.pool.serialize())
    shutdown(ctx, timeout_s=2.0)
    assert ctx.coordinator.state == State.STOPPED
    # Snapshot cleared — next startup starts fresh.
    assert persistence.snap is None


def test_startup_with_watchers_wires_pending_reval_callback(tmp_path):
    """The on_dispatch_callback wired in startup() flags pending_reval
    when a watcher fires NEW_KING_DETECTED."""
    from watchers import WatcherEvent

    class _FakeWatcher:
        def __init__(self):
            self.name = "king"
            self._events = []
            self._alive = True
        def start(self): pass
        def stop(self, timeout=None): self._alive = False
        def is_alive(self): return self._alive
        def poll_events(self):
            out, self._events = self._events, []
            return out
        def last_heartbeat(self): return 0.0
        def queue(self, ev): self._events.append(ev)

    fw = _FakeWatcher()
    transport = _FakeTransport()
    persistence = _MemPersist()
    ctx = startup(
        run_dir=tmp_path / "run", run_name="t",
        signal_dir=tmp_path / "sig",
        persistence=persistence, r2_transport=transport,
        watchers=[fw],
        full_every_tokens=250_000_000,
        submission_every_tokens=500_000_000,
        total_tokens=50_000_000_000,
    )
    # Add a candidate against K1.
    cand, _ = ctx.pool.add(
        artifact_path="s3://bucket/c1/",
        tokens_consumed_at_eval=12_000_000_000,
        king_hash="K1", lcb=0.022, mu_hat=0.038,
    )

    # Watcher fires NEW_KING_DETECTED (must be from TRAINING per FSM).
    fw.queue(WatcherEvent(event_type="new_king_detected",
                          payload={"king_hash": "K2"}))
    ctx.watcher_manager.tick()

    assert ctx.coordinator.state == State.SWAP_DECISION
    assert ctx.pool.alive()[0].pending_reval is True

    # Drive coordinator back to TRAINING for clean shutdown via SWAP_REJECTED.
    ctx.coordinator.dispatch(Event.SWAP_REJECTED)
    shutdown(ctx, timeout_s=2.0)


def test_shutdown_drains_uploader_and_transitions_coordinator(tmp_path):
    ctx = _ctx_for_test(tmp_path)
    # Enqueue a SUBMISSION; should drain.
    art = _good_artifact_dir(tmp_path)
    ctx.uploader.enqueue_dir(art, "key/p", UploadPriority.SUBMISSION)
    shutdown(ctx, timeout_s=5.0)
    assert ctx.coordinator.state == State.STOPPED
    assert ctx.uploader._worker is None


# ---------------------------------------------------------------------------
# handle_eval_cadence
# ---------------------------------------------------------------------------

def test_handle_eval_cadence_below_threshold_dispatches_eval_failed(tmp_path):
    ctx = _ctx_for_test(tmp_path)
    ctx.coordinator.dispatch(Event.EVAL_TRIGGER_FIRED)
    ctx.coordinator.dispatch(Event.EVAL_STARTED)
    art = _good_artifact_dir(tmp_path)

    out = handle_eval_cadence(ctx, artifact_path=art,
                               lcb=0.005, mu_hat=0.012)
    assert out == "below_threshold"
    assert ctx.coordinator.state == State.TRAINING
    assert ctx.pool.alive() == []
    shutdown(ctx, timeout_s=2.0)


def test_handle_eval_cadence_above_threshold_no_signal_stockpiles(tmp_path):
    """Threshold met + no HOTKEY_READY -> EVAL_STOCKPILED -> TRAINING."""
    ctx = _ctx_for_test(tmp_path)
    ctx.coordinator.dispatch(Event.EVAL_TRIGGER_FIRED)
    ctx.coordinator.dispatch(Event.EVAL_STARTED)
    art = _good_artifact_dir(tmp_path)

    out = handle_eval_cadence(ctx, artifact_path=art,
                               lcb=0.022, mu_hat=0.038)
    assert out == "stockpiled"
    assert ctx.coordinator.state == State.TRAINING
    assert len(ctx.pool.alive()) == 1
    # History records EVAL_STOCKPILED with reason.
    last = ctx.coordinator.history[-1]
    assert last[2] == Event.EVAL_STOCKPILED
    assert last[3]["reason"] == "no_hotkey_ready_signal"
    shutdown(ctx, timeout_s=2.0)


def test_handle_eval_cadence_above_threshold_with_signal_dispatches_passed(tmp_path):
    """Threshold met + HOTKEY_READY present -> EVAL_PASSED -> SUBMISSION_PENDING."""
    ctx = _ctx_for_test(tmp_path)
    (ctx.signal_dir / HOTKEY_READY_SIGNAL).write_text("subnet3:subnet3@5")
    ctx.coordinator.dispatch(Event.EVAL_TRIGGER_FIRED)
    ctx.coordinator.dispatch(Event.EVAL_STARTED)
    art = _good_artifact_dir(tmp_path)

    out = handle_eval_cadence(ctx, artifact_path=art,
                               lcb=0.022, mu_hat=0.038)
    assert out == "submission_pending"
    assert ctx.coordinator.state == State.SUBMISSION_PENDING
    assert len(ctx.pool.alive()) == 1
    shutdown(ctx, timeout_s=2.0)


def test_handle_eval_cadence_persists_pool_to_coordinator(tmp_path):
    """Side effect: pool snapshot must land in coordinator persistence
    after each cadence call (so a crash post-stockpile preserves the
    new candidate)."""
    ctx = _ctx_for_test(tmp_path)
    ctx.coordinator.dispatch(Event.EVAL_TRIGGER_FIRED)
    ctx.coordinator.dispatch(Event.EVAL_STARTED)
    art = _good_artifact_dir(tmp_path)

    handle_eval_cadence(ctx, artifact_path=art, lcb=0.022, mu_hat=0.038)
    assert len(ctx.coordinator.candidate_pool_snapshot) == 1
    shutdown(ctx, timeout_s=2.0)


def test_handle_eval_cadence_rejects_wrong_state(tmp_path):
    """Must be called from EVAL_RUNNING."""
    ctx = _ctx_for_test(tmp_path)
    art = _good_artifact_dir(tmp_path)
    with pytest.raises(RuntimeError, match="EVAL_RUNNING"):
        handle_eval_cadence(ctx, artifact_path=art, lcb=0.022, mu_hat=0.038)
    shutdown(ctx, timeout_s=2.0)


# ---------------------------------------------------------------------------
# handle_full_checkpoint
# ---------------------------------------------------------------------------

def test_handle_full_checkpoint_no_pending_just_saves(tmp_path):
    """No pending_reval candidates -> save_fn invoked; no orchestrator
    call (no king load, no candidate eval). Uploader enqueue still
    fires."""
    ctx = _ctx_for_test(tmp_path)
    save_calls = []
    free_calls = []
    summary = handle_full_checkpoint(
        ctx,
        save_fn=lambda: save_calls.append(True),
        free_training_state_fn=lambda: free_calls.append(True),
        load_king_fn=lambda: object(),
        free_king_fn=lambda h: None,
        download_candidate_fn=lambda key, p: True,
        load_candidate_fn=lambda p: object(),
        free_candidate_fn=lambda h: None,
        eval_pair_fn=lambda c, k: (0.020, 0.030),
        restore_training_state_fn=lambda: None,
        local_workdir=tmp_path,
        checkpoint_dir=_good_artifact_dir(tmp_path, "ckpt"),
        step=100,
    )
    assert save_calls == [True]
    assert free_calls == []           # no orchestrator -> no free
    assert summary["reval_summary"] is None
    assert summary["uploader_enqueue"] is True
    shutdown(ctx, timeout_s=2.0)


def test_handle_full_checkpoint_runs_reval_when_pending(tmp_path):
    """Pending_reval candidate -> orchestrator runs the OOM-safe protocol;
    reval_summary is populated."""
    ctx = _ctx_for_test(tmp_path)
    cand, _ = ctx.pool.add(
        artifact_path="s3://bucket/c1/",
        tokens_consumed_at_eval=12_000_000_000,
        king_hash="K0", lcb=0.022, mu_hat=0.038,
    )
    ctx.pool.mark_pending_reval_all_alive("K1")
    assert ctx.pool.alive()[0].pending_reval is True

    sequence = []
    summary = handle_full_checkpoint(
        ctx,
        save_fn=lambda: sequence.append("save"),
        free_training_state_fn=lambda: sequence.append("free_train"),
        load_king_fn=lambda: (sequence.append("load_king"), "k")[1],
        free_king_fn=lambda h: sequence.append("free_king"),
        download_candidate_fn=lambda key, p: (sequence.append(f"dl"), True)[1],
        load_candidate_fn=lambda p: (sequence.append("load_c"), p)[1],
        free_candidate_fn=lambda h: sequence.append("free_c"),
        eval_pair_fn=lambda c, k: (0.020, 0.030),
        restore_training_state_fn=lambda: sequence.append("restore"),
        local_workdir=tmp_path,
        checkpoint_dir=_good_artifact_dir(tmp_path, "ckpt"),
        step=100,
    )
    assert summary["reval_summary"].candidates_evaluated == 1
    # OOM ordering invariant.
    assert sequence.index("free_train") < sequence.index("load_c")
    # Candidate refreshed: pending_reval cleared, king updated.
    assert ctx.pool.alive()[0].pending_reval is False
    assert ctx.pool.alive()[0].king_hash == "K1"
    shutdown(ctx, timeout_s=2.0)


def test_handle_full_checkpoint_enqueues_at_full_checkpoint_priority(tmp_path):
    ctx = _ctx_for_test(tmp_path)
    handle_full_checkpoint(
        ctx,
        save_fn=lambda: None,
        free_training_state_fn=lambda: None,
        load_king_fn=lambda: object(),
        free_king_fn=lambda h: None,
        download_candidate_fn=lambda key, p: True,
        load_candidate_fn=lambda p: object(),
        free_candidate_fn=lambda h: None,
        eval_pair_fn=lambda c, k: (0.020, 0.030),
        restore_training_state_fn=lambda: None,
        local_workdir=tmp_path,
        checkpoint_dir=_good_artifact_dir(tmp_path, "ckpt"),
        step=100,
    )
    # The uploader's queue contains a FULL_CHECKPOINT entry (not yet
    # processed because we don't call process_one_pending here).
    assert any(it.priority == UploadPriority.FULL_CHECKPOINT
               for it in ctx.uploader._items)
    shutdown(ctx, timeout_s=2.0)


# ---------------------------------------------------------------------------
# handle_submission_pending (composes first-submit gate + hotkey_ready)
# ---------------------------------------------------------------------------

def test_handle_submission_pending_composes_first_submit_and_hotkey_ready(tmp_path):
    """First-submission flow: PAUSE flag armed, APPROVE touched, then
    HOTKEY_READY processed -> submitted."""
    ctx = _ctx_for_test(tmp_path)
    cand, _ = ctx.pool.add(
        artifact_path=str(_good_artifact_dir(tmp_path)),
        tokens_consumed_at_eval=12_000_000_000,
        king_hash="K1", lcb=0.022, mu_hat=0.038,
    )
    art = _good_artifact_dir(tmp_path, "sub_art")
    (ctx.signal_dir / PAUSE_BEFORE_FIRST_SUBMIT).write_text("armed")
    (ctx.signal_dir / APPROVE_FIRST_SUBMIT).write_text("ok")
    (ctx.signal_dir / HOTKEY_READY_SIGNAL).write_text(f"subnet3:hk:{cand.id}")

    # Set up SUBMISSION_PENDING.
    ctx.coordinator.dispatch(Event.EVAL_TRIGGER_FIRED)
    ctx.coordinator.dispatch(Event.EVAL_STARTED)
    ctx.coordinator.dispatch(Event.EVAL_PASSED)

    out = handle_submission_pending(
        ctx,
        read_seen_fn=lambda: set(),
        submit_fn=lambda w, hk, ss58, c: {"success": True},
        candidate_artifact_to_local_fn=lambda c: art,
        wallet_resolver=lambda w, h: "5HgDyvFUXW3NS46dQ45HiJvE3YUGPJt483xCy57qSCD9WZRa",
        first_submit_sleep_fn=lambda s: None,
    )
    assert out["first_submit_gate"] == "approved"
    assert out["hotkey_ready"] == "submitted"
    assert ctx.coordinator.first_submit_gate_passed is True
    shutdown(ctx, timeout_s=2.0)


def test_handle_submission_pending_first_submit_rejected_returns_early(tmp_path):
    ctx = _ctx_for_test(tmp_path)
    cand, _ = ctx.pool.add(
        artifact_path=str(_good_artifact_dir(tmp_path)),
        tokens_consumed_at_eval=12_000_000_000,
        king_hash="K1", lcb=0.022, mu_hat=0.038,
    )
    (ctx.signal_dir / PAUSE_BEFORE_FIRST_SUBMIT).write_text("armed")
    (ctx.signal_dir / "REJECT_FIRST_SUBMIT").write_text("no")

    ctx.coordinator.dispatch(Event.EVAL_TRIGGER_FIRED)
    ctx.coordinator.dispatch(Event.EVAL_STARTED)
    ctx.coordinator.dispatch(Event.EVAL_PASSED)

    out = handle_submission_pending(
        ctx,
        read_seen_fn=lambda: set(),
        submit_fn=lambda w, hk, ss58, c: {"success": True},
        first_submit_sleep_fn=lambda s: None,
    )
    assert out["first_submit_gate"] == "rejected"
    assert out["hotkey_ready"] is None       # never reached
    assert ctx.coordinator.state == State.TERMINAL_ERROR
    shutdown(ctx, timeout_s=2.0)


# ---------------------------------------------------------------------------
# Periodic operator-facing files
# ---------------------------------------------------------------------------

def test_update_morning_review_writes_file(tmp_path):
    ctx = _ctx_for_test(tmp_path)
    ctx.pool.add(
        artifact_path="s3://b/c1/",
        tokens_consumed_at_eval=12_000_000_000,
        king_hash="K1", lcb=0.022, mu_hat=0.038,
    )
    target = update_morning_review(ctx)
    assert target.exists()
    assert target.name == MORNING_REVIEW_FILE
    text = target.read_text()
    assert "Active candidates (1 alive)" in text
    assert ctx.run_name in text
    shutdown(ctx, timeout_s=2.0)


def test_write_heartbeat_atomically(tmp_path):
    ctx = _ctx_for_test(tmp_path)
    target = write_heartbeat(ctx)
    assert target.exists()
    payload = json.loads(target.read_text())
    assert payload["coordinator_state"] == "training"
    assert payload["candidate_pool"]["alive"] == 0
    assert "uploader_telemetry" in payload
    shutdown(ctx, timeout_s=2.0)


# ---------------------------------------------------------------------------
# 10-step mock training loop integration
# ---------------------------------------------------------------------------

def test_ten_step_mock_training_loop_end_to_end(tmp_path):
    """Drives a 10-step fake training loop through the driver entry
    points. Exercises:
      - Coordinator stays in TRAINING throughout
      - One eval cadence at step 5 -> stockpiled (no signal)
      - One full_checkpoint at step 8 -> save runs (no pending_reval)
      - Heartbeat + morning_review written periodically
      - Shutdown drains cleanly
    """
    ctx = _ctx_for_test(tmp_path)
    save_calls = 0
    eval_outcomes: list = []

    for step in range(1, 11):
        ctx.tokens_consumed = step * 100_000_000

        # Fake "submission cadence" at step 5 (above threshold).
        if step == 5:
            ctx.coordinator.dispatch(Event.EVAL_TRIGGER_FIRED)
            ctx.coordinator.dispatch(Event.EVAL_STARTED)
            outcome = handle_eval_cadence(
                ctx,
                artifact_path=_good_artifact_dir(tmp_path, f"art_{step}"),
                lcb=0.022, mu_hat=0.038,
            )
            eval_outcomes.append(outcome)

        # Fake "full checkpoint cadence" at step 8.
        if step == 8:
            handle_full_checkpoint(
                ctx,
                save_fn=lambda: None,
                free_training_state_fn=lambda: None,
                load_king_fn=lambda: object(),
                free_king_fn=lambda h: None,
                download_candidate_fn=lambda key, p: True,
                load_candidate_fn=lambda p: object(),
                free_candidate_fn=lambda h: None,
                eval_pair_fn=lambda c, k: (0.020, 0.030),
                restore_training_state_fn=lambda: None,
                local_workdir=tmp_path,
                checkpoint_dir=_good_artifact_dir(tmp_path, f"ckpt_{step}"),
                step=step,
            )
            save_calls += 1

        # Heartbeat every 3 steps.
        if step % 3 == 0:
            write_heartbeat(ctx)
            update_morning_review(ctx)

    # Assertions.
    assert eval_outcomes == ["stockpiled"]
    assert save_calls == 1
    assert ctx.coordinator.state == State.TRAINING
    assert len(ctx.pool.alive()) == 1
    assert (ctx.run_dir / HEARTBEAT_FILE).exists()
    assert (ctx.run_dir / MORNING_REVIEW_FILE).exists()
    shutdown(ctx, timeout_s=5.0)
    assert ctx.coordinator.state == State.STOPPED


# ---------------------------------------------------------------------------
# REQUEST_STOP signal / context inspection
# ---------------------------------------------------------------------------

def test_stop_requested_property_reads_signal_file(tmp_path):
    ctx = _ctx_for_test(tmp_path)
    assert ctx.stop_requested is False
    (ctx.signal_dir / REQUEST_STOP_SIGNAL).write_text("from-test")
    assert ctx.stop_requested is True
    shutdown(ctx, timeout_s=2.0)


# ---------------------------------------------------------------------------
# Inert isolation
# ---------------------------------------------------------------------------

def test_driver_no_train_v1_import():
    import ast as _ast
    src = Path(driver_mod.__file__).read_text()
    tree = _ast.parse(src)
    for node in _ast.walk(tree):
        if isinstance(node, _ast.Import):
            for alias in node.names:
                assert "train_v1" not in alias.name
        if isinstance(node, _ast.ImportFrom):
            assert node.module is None or "train_v1" not in node.module
    assert not hasattr(driver_mod, "train_v1")
    # Even importing driver must not pull train_v1 in transitively.
    assert "train_v1" not in sys.modules


def test_driver_no_gate_keys_exposure():
    import ast as _ast
    src = Path(driver_mod.__file__).read_text()
    tree = _ast.parse(src)
    for node in _ast.walk(tree):
        if isinstance(node, _ast.Name):
            assert node.id != "GATE_KEYS"
            assert node.id != "ARCH_INVARIANTS"
        if isinstance(node, _ast.Attribute):
            assert node.attr != "GATE_KEYS"
            assert node.attr != "ARCH_INVARIANTS"
    assert not hasattr(driver_mod, "GATE_KEYS")
    assert not hasattr(driver_mod, "ARCH_INVARIANTS")
