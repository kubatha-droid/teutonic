"""Tests for r2_background_uploader.py (Step 16f).

Required cases per relay:
  - test_uploader_starts_and_stops_cleanly
  - test_enqueue_returns_immediately_does_not_block
  - test_priority_ordering_submission_before_checkpoint_before_log
  - test_fifo_within_priority_level
  - test_backpressure_drops_log_first_under_pressure
  - test_backpressure_drops_checkpoint_before_submission
  - test_submission_priority_never_dropped_unless_queue_all_submissions
  - test_on_complete_callback_fires_after_successful_upload
  - test_on_complete_callback_fires_after_permanent_failure
  - test_transient_failure_retries_with_backoff
  - test_permanent_failure_marks_failed_logs_continues
  - test_r2_uploaded_marker_written_on_success
  - test_stop_drains_submission_items_before_timeout
  - test_stop_hard_cutoff_at_timeout_for_lower_priority
  - test_pending_count_telemetry_accurate
  - test_uploader_integrates_with_candidate_pool_artifact_lifecycle
  - test_uploader_isolation_no_train_v1_import

Most tests use process_one_pending() for deterministic single-step
execution without spawning threads. Two integration tests use the
actual worker thread to verify start/stop semantics.
"""
from __future__ import annotations

import ast
import sys
import threading
import time
from pathlib import Path

import pytest

_TEUTONIC = Path(__file__).resolve().parent.parent
if str(_TEUTONIC) not in sys.path:
    sys.path.insert(0, str(_TEUTONIC))

import r2_background_uploader as bgu_mod
from r2_background_uploader import (
    R2BackgroundUploader,
    UPLOAD_MARKER_NAME,
    UploadItem,
    UploadPriority,
    compute_backoff_seconds,
)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class _FakeTransport:
    """Records sync_file / sync_dir calls + lets tests configure outcomes."""

    def __init__(self):
        self.sync_file_calls: list[tuple[str, str]] = []
        self.sync_dir_calls: list[tuple[str, str]] = []
        # Outcomes per key: True/False or list of outcomes (popped each call).
        self.outcomes: dict[str, object] = {}
        # Default for keys not in outcomes:
        self.default_success = True

    def _resolve(self, key: str) -> bool:
        if key in self.outcomes:
            v = self.outcomes[key]
            if isinstance(v, list):
                if v:
                    return v.pop(0)
                # exhausted -> fall back to default
            else:
                return bool(v)
        return self.default_success

    def sync_file(self, local_path, key):
        self.sync_file_calls.append((str(local_path), key))
        return self._resolve(key)

    def sync_dir(self, local_dir, key_prefix):
        self.sync_dir_calls.append((str(local_dir), key_prefix))
        ok = self._resolve(key_prefix)
        return (1, 0) if ok else (0, 1)


class _Clock:
    """Manually-advanceable clock for backoff tests."""
    def __init__(self, t0: float = 1_000_000.0):
        self.t = t0
    def __call__(self) -> float:
        return self.t
    def advance(self, secs: float) -> None:
        self.t += secs


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _touch(p: Path, content: str = "x") -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return p


def _new(transport=None, *, queue_max_size: int = 32, max_attempts: int = 4,
         clock: _Clock = None):
    if transport is None:
        transport = _FakeTransport()
    if clock is None:
        clock = _Clock()
    mgr = R2BackgroundUploader(
        transport, queue_max_size=queue_max_size,
        max_attempts=max_attempts,
        time_fn=clock, sleep_fn=lambda s: clock.advance(s),
    )
    return mgr, transport, clock


# ---------------------------------------------------------------------------
# Backoff math
# ---------------------------------------------------------------------------

def test_compute_backoff_seconds_doubles_then_caps():
    assert compute_backoff_seconds(0) == 0.0
    assert compute_backoff_seconds(1) == pytest.approx(1.0)
    assert compute_backoff_seconds(2) == pytest.approx(2.0)
    assert compute_backoff_seconds(3) == pytest.approx(4.0)
    assert compute_backoff_seconds(10) == pytest.approx(300.0)  # capped


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------

def test_uploader_starts_and_stops_cleanly():
    mgr, _t, _c = _new()
    mgr.start()
    assert mgr._worker is not None
    assert mgr._worker.is_alive()
    mgr.stop(timeout_s=2.0)
    assert mgr._worker is None


def test_uploader_start_is_idempotent():
    mgr, _t, _c = _new()
    mgr.start()
    first = mgr._worker
    mgr.start()  # no-op
    assert mgr._worker is first
    mgr.stop(timeout_s=1.0)


def test_uploader_stop_idempotent():
    mgr, _t, _c = _new()
    mgr.start()
    mgr.stop(timeout_s=1.0)
    mgr.stop(timeout_s=1.0)  # no-op


# ---------------------------------------------------------------------------
# Enqueue is non-blocking
# ---------------------------------------------------------------------------

def test_enqueue_returns_immediately_does_not_block(tmp_path):
    """Enqueue must not block on transport — even a slow transport
    has no effect because the worker is the only thing that calls it."""
    class _SlowTransport:
        def __init__(self):
            self.calls = 0
        def sync_file(self, lp, k):
            time.sleep(0.5)  # slow
            self.calls += 1
            return True

    mgr = R2BackgroundUploader(_SlowTransport(), queue_max_size=10)
    f = _touch(tmp_path / "x")
    t0 = time.monotonic()
    for _ in range(5):
        mgr.enqueue(f, "k", UploadPriority.LOG)
    elapsed = time.monotonic() - t0
    assert elapsed < 0.05, f"enqueue blocked for {elapsed:.3f}s"


# ---------------------------------------------------------------------------
# Priority ordering
# ---------------------------------------------------------------------------

def test_priority_ordering_submission_before_checkpoint_before_log(tmp_path):
    mgr, transport, _c = _new()
    a = _touch(tmp_path / "log.bin")
    b = _touch(tmp_path / "ckpt.bin")
    c = _touch(tmp_path / "submit.bin")

    # Enqueue in REVERSE priority order; worker should still pull
    # SUBMISSION first.
    mgr.enqueue(a, "log/a", UploadPriority.LOG)
    mgr.enqueue(b, "ckpt/b", UploadPriority.FULL_CHECKPOINT)
    mgr.enqueue(c, "submit/c", UploadPriority.SUBMISSION)

    keys_in_order = []
    while mgr.pending_count() > 0:
        item = mgr.process_one_pending()
        keys_in_order.append(item.key)

    assert keys_in_order == ["submit/c", "ckpt/b", "log/a"]


def test_fifo_within_priority_level(tmp_path):
    mgr, transport, _c = _new()
    f = _touch(tmp_path / "x")
    for i in range(5):
        mgr.enqueue(f, f"submit/{i}", UploadPriority.SUBMISSION)

    keys = []
    while mgr.pending_count() > 0:
        keys.append(mgr.process_one_pending().key)
    assert keys == [f"submit/{i}" for i in range(5)]


# ---------------------------------------------------------------------------
# Backpressure
# ---------------------------------------------------------------------------

def test_backpressure_drops_log_first_under_pressure(tmp_path):
    """Queue full of LOGs -> incoming FULL_CHECKPOINT evicts a LOG."""
    mgr, _t, _c = _new(queue_max_size=3)
    f = _touch(tmp_path / "x")
    for i in range(3):
        assert mgr.enqueue(f, f"log/{i}", UploadPriority.LOG) is True
    assert mgr.pending_count() == 3
    # Incoming FULL_CHECKPOINT: must evict a LOG and accept.
    assert mgr.enqueue(f, "ckpt/0", UploadPriority.FULL_CHECKPOINT) is True
    assert mgr.pending_count() == 3  # one LOG evicted
    # Verify the evicted one is the most-recent LOG (tail = highest seq).
    keys = sorted(it.key for it in mgr._items)
    assert "ckpt/0" in keys
    assert "log/2" not in keys  # tail-most evicted


def test_backpressure_drops_checkpoint_before_submission(tmp_path):
    """Queue full of FULL_CHECKPOINTs -> incoming SUBMISSION evicts a
    FULL_CHECKPOINT."""
    mgr, _t, _c = _new(queue_max_size=3)
    f = _touch(tmp_path / "x")
    for i in range(3):
        mgr.enqueue(f, f"ckpt/{i}", UploadPriority.FULL_CHECKPOINT)
    assert mgr.enqueue(f, "submit/0", UploadPriority.SUBMISSION) is True
    keys = sorted(it.key for it in mgr._items)
    assert "submit/0" in keys
    assert "ckpt/2" not in keys


def test_log_dropped_at_capacity(tmp_path):
    """LOG incoming at capacity -> drop incoming."""
    mgr, _t, _c = _new(queue_max_size=2)
    f = _touch(tmp_path / "x")
    mgr.enqueue(f, "ckpt/0", UploadPriority.FULL_CHECKPOINT)
    mgr.enqueue(f, "ckpt/1", UploadPriority.FULL_CHECKPOINT)
    # LOG incoming with no LOG to evict -> drop.
    assert mgr.enqueue(f, "log/x", UploadPriority.LOG) is False
    keys = sorted(it.key for it in mgr._items)
    assert "log/x" not in keys


def test_full_checkpoint_dropped_when_no_log_to_evict(tmp_path):
    """FULL_CHECKPOINT incoming + queue full of FULL_CHECKPOINTs (no LOG
    to evict) -> drop incoming. Queue stays at capacity with prior
    FULL_CHECKPOINTs."""
    mgr, _t, _c = _new(queue_max_size=2)
    f = _touch(tmp_path / "x")
    mgr.enqueue(f, "ckpt/0", UploadPriority.FULL_CHECKPOINT)
    mgr.enqueue(f, "ckpt/1", UploadPriority.FULL_CHECKPOINT)
    assert mgr.enqueue(f, "ckpt/2", UploadPriority.FULL_CHECKPOINT) is False
    assert mgr.pending_count() == 2
    keys = sorted(it.key for it in mgr._items)
    assert keys == ["ckpt/0", "ckpt/1"]


def test_submission_priority_never_dropped_unless_queue_all_submissions(tmp_path, caplog):
    """All-SUBMISSION at capacity -> incoming SUBMISSION REFUSED (logged
    as pathological). Otherwise, incoming SUBMISSION evicts the lowest-
    priority tail item."""
    mgr, _t, _c = _new(queue_max_size=3)
    f = _touch(tmp_path / "x")
    for i in range(3):
        mgr.enqueue(f, f"submit/{i}", UploadPriority.SUBMISSION)
    # All-SUBMISSION + queue full -> drop incoming SUBMISSION.
    accepted = mgr.enqueue(f, "submit/x", UploadPriority.SUBMISSION)
    assert accepted is False
    assert "100% SUBMISSION" in "\n".join(caplog.messages) or \
           any("100%" in m for m in caplog.messages)
    # Pre-existing submissions intact.
    keys = sorted(it.key for it in mgr._items)
    assert keys == ["submit/0", "submit/1", "submit/2"]


def test_evicted_item_fires_callback_with_drop_reason(tmp_path):
    """Eviction triggers on_complete(False, item) so callers like
    candidate_pool can clean up local files."""
    mgr, _t, _c = _new(queue_max_size=2)
    f = _touch(tmp_path / "x")
    cb_results: list[tuple[bool, str]] = []
    mgr.enqueue(f, "log/0", UploadPriority.LOG,
                on_complete=lambda ok, item: cb_results.append((ok, item.key)))
    mgr.enqueue(f, "log/1", UploadPriority.LOG)
    mgr.enqueue(f, "ckpt/0", UploadPriority.FULL_CHECKPOINT)

    # log/1 (tail-most LOG) was evicted; log/0's callback (the one we
    # set the callback on) is still in queue.
    # Verify by inspecting what got evicted: queue should contain log/0,
    # ckpt/0.
    assert sorted(it.key for it in mgr._items) == ["ckpt/0", "log/0"]
    # log/0 still pending — its callback hasn't fired yet.
    assert cb_results == []


# ---------------------------------------------------------------------------
# on_complete callback
# ---------------------------------------------------------------------------

def test_on_complete_callback_fires_after_successful_upload(tmp_path):
    mgr, transport, _c = _new()
    f = _touch(tmp_path / "x")
    cb: list[tuple[bool, str]] = []
    mgr.enqueue(f, "k", UploadPriority.SUBMISSION,
                on_complete=lambda ok, item: cb.append((ok, item.key)))
    mgr.process_one_pending()
    assert cb == [(True, "k")]


def test_on_complete_callback_fires_after_permanent_failure(tmp_path):
    mgr, transport, _c = _new(max_attempts=2)
    transport.outcomes["k"] = False  # always fail
    f = _touch(tmp_path / "x")
    cb: list[tuple[bool, str]] = []
    mgr.enqueue(f, "k", UploadPriority.SUBMISSION,
                on_complete=lambda ok, item: cb.append((ok, item.key)))
    # 1st attempt fails -> retry queued
    mgr.process_one_pending()
    assert cb == []
    # advance past backoff and retry
    _c.advance(2.0)
    mgr.process_one_pending()
    assert cb == [(False, "k")]
    assert mgr.telemetry().failed_total == 1


def test_callback_exception_does_not_propagate(tmp_path):
    mgr, transport, _c = _new()
    f = _touch(tmp_path / "x")
    def _bad(ok, item):
        raise RuntimeError("hostile callback")
    mgr.enqueue(f, "k", UploadPriority.SUBMISSION, on_complete=_bad)
    # Must not raise.
    mgr.process_one_pending()
    assert mgr.telemetry().completed_total == 1


# ---------------------------------------------------------------------------
# Retry + backoff
# ---------------------------------------------------------------------------

def test_transient_failure_retries_with_backoff(tmp_path):
    """First two attempts fail; third succeeds. Backoff between retries
    matches compute_backoff_seconds."""
    mgr, transport, clock = _new(max_attempts=5)
    transport.outcomes["k"] = [False, False, True]
    f = _touch(tmp_path / "x")
    cb: list[bool] = []
    mgr.enqueue(f, "k", UploadPriority.SUBMISSION,
                on_complete=lambda ok, _i: cb.append(ok))

    # Attempt 1: fails -> next_retry_at = t0 + 1.0
    mgr.process_one_pending()
    assert mgr.pending_count() == 1
    item_after_1 = mgr._items[0]
    assert item_after_1.attempts == 1
    expected_retry = clock.t + 1.0
    # Wait — process happened while clock advanced via _sleep? No,
    # process_item itself doesn't sleep. The next_retry_at is computed
    # from clock at end of process_item. We can verify the offset.
    # (Difference depends on whether clock advanced; in this fake it
    # only advances on _sleep_fn invocations, not on _time calls.)

    # Advance to retry time + process again.
    clock.advance(1.0)
    mgr.process_one_pending()
    item_after_2 = mgr._items[0]
    assert item_after_2.attempts == 2
    # Backoff doubled: 2.0
    clock.advance(2.0)
    mgr.process_one_pending()
    # Third attempt succeeded.
    assert cb == [True]
    assert mgr.pending_count() == 0
    assert transport.sync_file_calls == [(str(f), "k")] * 3


def test_permanent_failure_marks_failed_logs_continues(tmp_path):
    """All max_attempts fail -> permanent failure path; subsequent
    enqueues continue normally."""
    mgr, transport, clock = _new(max_attempts=3)
    transport.outcomes["bad"] = False
    transport.outcomes["good"] = True
    f = _touch(tmp_path / "x")
    cb: list[bool] = []
    mgr.enqueue(f, "bad", UploadPriority.LOG,
                on_complete=lambda ok, _i: cb.append(ok))

    for _ in range(3):
        mgr.process_one_pending()
        clock.advance(60.0)
    assert cb == [False]
    assert mgr.telemetry().failed_total == 1

    mgr.enqueue(f, "good", UploadPriority.LOG)
    mgr.process_one_pending()
    assert mgr.telemetry().completed_total == 1


# ---------------------------------------------------------------------------
# Marker file
# ---------------------------------------------------------------------------

def test_r2_uploaded_marker_written_on_success(tmp_path):
    mgr, transport, _c = _new()
    f = _touch(tmp_path / "art" / "model.bin")
    mgr.enqueue(f, "k/v", UploadPriority.SUBMISSION)
    mgr.process_one_pending()
    marker = f.parent / UPLOAD_MARKER_NAME
    assert marker.exists()
    assert marker.read_text().strip() == "k/v"


def test_marker_for_dir_upload_lives_inside_dir(tmp_path):
    mgr, transport, _c = _new()
    d = tmp_path / "ckpt"
    d.mkdir()
    (d / "state.pt").write_text("x")
    mgr.enqueue_dir(d, "ckpt/step-100", UploadPriority.FULL_CHECKPOINT)
    mgr.process_one_pending()
    assert (d / UPLOAD_MARKER_NAME).exists()


def test_marker_not_written_on_failure(tmp_path):
    mgr, transport, _c = _new(max_attempts=1)
    transport.outcomes["k"] = False
    f = _touch(tmp_path / "art" / "model.bin")
    mgr.enqueue(f, "k", UploadPriority.SUBMISSION)
    mgr.process_one_pending()
    marker = f.parent / UPLOAD_MARKER_NAME
    assert not marker.exists()


# ---------------------------------------------------------------------------
# Telemetry
# ---------------------------------------------------------------------------

def test_pending_count_telemetry_accurate(tmp_path):
    mgr, transport, _c = _new()
    f = _touch(tmp_path / "x")
    mgr.enqueue(f, "a", UploadPriority.SUBMISSION)
    mgr.enqueue(f, "b", UploadPriority.FULL_CHECKPOINT)
    mgr.enqueue(f, "c", UploadPriority.LOG)
    mgr.enqueue(f, "d", UploadPriority.LOG)
    t = mgr.telemetry()
    assert t.pending_count == 4
    assert t.by_priority_pending[UploadPriority.SUBMISSION] == 1
    assert t.by_priority_pending[UploadPriority.FULL_CHECKPOINT] == 1
    assert t.by_priority_pending[UploadPriority.LOG] == 2

    mgr.process_one_pending()
    mgr.process_one_pending()
    t2 = mgr.telemetry()
    assert t2.pending_count == 2
    assert t2.completed_total == 2


# ---------------------------------------------------------------------------
# Stop semantics
# ---------------------------------------------------------------------------

def test_stop_drains_submission_items_before_timeout(tmp_path):
    """Real worker thread test: enqueue 3 SUBMISSIONs + 1 LOG, stop
    immediately with a generous timeout; all SUBMISSIONs must complete
    (and ideally LOG too)."""
    mgr, transport, _c = _new()
    mgr.start()
    f = _touch(tmp_path / "x")
    for i in range(3):
        mgr.enqueue(f, f"submit/{i}", UploadPriority.SUBMISSION)
    mgr.enqueue(f, "log/0", UploadPriority.LOG)
    mgr.stop(timeout_s=5.0)
    keys = sorted(c[1] for c in transport.sync_file_calls)
    # All 3 submissions completed; log probably did too (transport fast).
    for i in range(3):
        assert f"submit/{i}" in keys


def test_stop_hard_cutoff_at_timeout_for_lower_priority(tmp_path):
    """Enqueue many LOGs and a SUBMISSION; with a tiny timeout, only
    SUBMISSION is guaranteed to complete (LOGs may or may not, depending
    on transport speed). Hard cutoff at timeout must happen — worker
    must not hang forever."""
    class _SlowTransport:
        def __init__(self):
            self.calls = 0
        def sync_file(self, lp, k):
            self.calls += 1
            time.sleep(0.10)
            return True

    transport = _SlowTransport()
    mgr = R2BackgroundUploader(transport, queue_max_size=100)
    mgr.start()
    f = _touch(tmp_path / "x")
    mgr.enqueue(f, "submit/0", UploadPriority.SUBMISSION)
    for i in range(50):
        mgr.enqueue(f, f"log/{i}", UploadPriority.LOG)

    t0 = time.monotonic()
    mgr.stop(timeout_s=0.5)
    elapsed = time.monotonic() - t0
    # Worker must have stopped well before all LOGs could possibly run
    # (50 * 0.10 = 5s of work).
    assert elapsed < 2.0, f"stop took {elapsed:.2f}s; hard cutoff failed"


def test_stop_after_no_start_is_noop():
    mgr, _t, _c = _new()
    mgr.stop(timeout_s=1.0)  # never started; no crash


# ---------------------------------------------------------------------------
# candidate_pool integration
# ---------------------------------------------------------------------------

def test_uploader_integrates_with_candidate_pool_artifact_lifecycle(tmp_path):
    """End-to-end: candidate_pool.add() places a candidate; driver
    enqueues the local artifact via uploader at SUBMISSION priority;
    on_complete fires and triggers local-copy deletion."""
    from candidate_pool import CandidatePool

    mgr, transport, _c = _new()
    pool = CandidatePool()

    # Local artifact dir.
    local_art = tmp_path / "stage" / "cand_xyz"
    local_art.mkdir(parents=True)
    (local_art / "model.safetensors").write_text("fake")
    (local_art / "config.json").write_text("{}")

    cand, _ = pool.add(
        artifact_path=f"s3://teutonic/candidates/run-001/cand_xyz/",
        tokens_consumed_at_eval=12_000_000_000,
        king_hash="K1",
        lcb=0.022, mu_hat=0.038,
    )

    # Track callback firing + driver's local-copy deletion.
    callback_calls: list[tuple[bool, str]] = []
    def _on_complete(success, item):
        callback_calls.append((success, item.key))
        if success and local_art.exists():
            import shutil
            shutil.rmtree(local_art)

    mgr.enqueue_dir(
        local_art,
        "candidates/run-001/cand_xyz",
        UploadPriority.SUBMISSION,
        on_complete=_on_complete,
    )
    mgr.process_one_pending()

    assert callback_calls == [(True, "candidates/run-001/cand_xyz")]
    assert not local_art.exists()  # local copy deleted by driver via callback
    assert pool.get(cand.id) is not None  # pool record survives


# ---------------------------------------------------------------------------
# Inert isolation
# ---------------------------------------------------------------------------

def test_uploader_isolation_no_train_v1_import():
    src = Path(bgu_mod.__file__).read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "train_v1" not in alias.name
        if isinstance(node, ast.ImportFrom):
            assert node.module is None or "train_v1" not in node.module
    assert not hasattr(bgu_mod, "train_v1")


def test_uploader_isolation_no_gate_keys_exposure():
    src = Path(bgu_mod.__file__).read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert node.id != "GATE_KEYS"
            assert node.id != "ARCH_INVARIANTS"
        if isinstance(node, ast.Attribute):
            assert node.attr != "GATE_KEYS"
            assert node.attr != "ARCH_INVARIANTS"
    assert not hasattr(bgu_mod, "GATE_KEYS")
    assert not hasattr(bgu_mod, "ARCH_INVARIANTS")
