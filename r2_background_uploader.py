"""Background R2 uploader for Teutonic-VIII (Step 16f).

Adds a scheduling layer on top of R2Uploader's transport API. Decouples
the training loop from R2 throughput so a slow upload (or a brief R2
outage) does not stall training.

Design:
  - Single worker THREAD (not subprocess). See process-model rationale
    below.
  - Three-tier priority queue:
        SUBMISSION       (0) — candidate artifacts; never dropped
        FULL_CHECKPOINT  (1) — 250M-token full ckpts; drop only under
                                extreme pressure (queue 100% full and
                                no LOG items to evict)
        LOG              (2) — logs/metrics/digests; drop first
  - Backpressure on enqueue: at capacity, evict from queue tail
    (lowest priority + most recent) to make room for higher-priority
    incoming items; drop incoming for low-priority items if the queue
    cannot be evicted to.
  - Retry with exponential backoff (1s -> 5min cap) on transient
    failures.
  - Marker file `.r2_uploaded` written next to local artifact on
    success; signals "safe to delete local copy".
  - on_complete callback fires after success OR permanent failure.

Process-model rationale (thread vs subprocess):
  Subprocess pattern (used by watchers) buys isolation against
  long-running blocking calls (boto3 client deadlock, infinite-retry
  bittensor calls) that wouldn't time out cleanly. The R2 transport
  layer already handles its own exceptions (R2Uploader.sync_file
  returns False rather than propagating boto3 errors), and boto3
  uploads have intrinsic timeouts. The marginal isolation gain does
  not justify multiprocessing.Queue cross-process item serialization
  + on_complete callback pickling. A daemon thread with a Condition-
  guarded list is simpler and equally robust for our throughput.

Inert isolation:
  - Does NOT import train_v1.
  - Does NOT expose GATE_KEYS / ARCH_INVARIANTS.
"""
from __future__ import annotations

import bisect
import logging
import threading
import time
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Callable, Optional

log = logging.getLogger("r2_background_uploader")


# ---------------------------------------------------------------------------
# Priority + item
# ---------------------------------------------------------------------------

class UploadPriority(IntEnum):
    """Lower value = more important."""
    SUBMISSION = 0
    FULL_CHECKPOINT = 1
    LOG = 2


# Backoff schedule: 1s, 2s, 4s, 8s, ..., capped at 5 minutes (300s).
RETRY_BACKOFF_INITIAL_SEC: float = 1.0
RETRY_BACKOFF_CAP_SEC: float = 300.0
DEFAULT_MAX_ATTEMPTS: int = 8                    # ~ minutes of cumulative retries
UPLOAD_MARKER_NAME: str = ".r2_uploaded"


@dataclass(order=False)
class UploadItem:
    priority: int                                # IntEnum.value
    seq: int                                     # FIFO tiebreaker within priority
    local_path: Path
    key: str
    is_dir: bool                                 # True for sync_dir, False for sync_file
    on_complete: Optional[Callable[[bool, "UploadItem"], None]] = None
    attempts: int = 0
    next_retry_at: float = 0.0                   # 0 = ready immediately
    enqueued_at: float = 0.0
    last_error: Optional[str] = None

    # Sort key: (priority, next_retry_at, seq) — priority dominates,
    # then ready-time, then FIFO. Higher-priority items always pop first
    # even if their retry window pushes them later than a low-priority
    # item; the worker checks readiness independently.
    @property
    def sort_key(self) -> tuple:
        return (self.priority, self.next_retry_at, self.seq)


@dataclass
class UploaderTelemetry:
    pending_count: int = 0
    completed_total: int = 0
    failed_total: int = 0
    dropped_total: int = 0
    last_error: Optional[str] = None
    by_priority_pending: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Backoff helper
# ---------------------------------------------------------------------------

def compute_backoff_seconds(attempt: int) -> float:
    """attempt=1 -> 1s, attempt=2 -> 2s, ..., capped at RETRY_BACKOFF_CAP_SEC."""
    if attempt < 1:
        return 0.0
    delay = RETRY_BACKOFF_INITIAL_SEC * (2 ** (attempt - 1))
    return min(delay, RETRY_BACKOFF_CAP_SEC)


# ---------------------------------------------------------------------------
# Uploader
# ---------------------------------------------------------------------------

class R2BackgroundUploader:
    """Thread-backed scheduling layer over R2Uploader transport.

    Lifecycle:
      mgr = R2BackgroundUploader(transport, queue_max_size=128)
      mgr.start()
      ... mgr.enqueue(...) repeatedly ...
      mgr.stop(timeout_s=300)
    """

    def __init__(
        self,
        transport,
        *,
        queue_max_size: int = 128,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        time_fn: Callable[[], float] = time.time,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self.transport = transport
        self.queue_max_size = queue_max_size
        self.max_attempts = max_attempts
        self._time = time_fn
        self._sleep = sleep_fn
        self._items: list[UploadItem] = []        # sorted by sort_key
        self._cond = threading.Condition()
        self._seq_counter = 0
        self._stop_event = threading.Event()
        self._stop_deadline: Optional[float] = None
        self._worker: Optional[threading.Thread] = None
        self._completed_total = 0
        self._failed_total = 0
        self._dropped_total = 0
        self._last_error: Optional[str] = None

    # ---- start / stop ----------------------------------------------------

    def start(self) -> None:
        if self._worker is not None:
            return
        self._stop_event.clear()
        t = threading.Thread(
            target=self._worker_loop,
            name="r2-bg-uploader",
            daemon=True,
        )
        self._worker = t
        t.start()

    def stop(self, timeout_s: float = 300.0) -> None:
        """Drain SUBMISSION items first; best-effort drain rest; hard-cutoff
        at timeout. Idempotent."""
        if self._worker is None:
            return
        deadline = self._time() + max(0.0, timeout_s)
        with self._cond:
            self._stop_deadline = deadline
            self._cond.notify_all()
        # Worker will exit when:
        #   (a) all SUBMISSION items processed AND queue empty OR no time left
        #   (b) deadline reached -> _stop_event raised by main thread
        #
        # Wait until deadline, then force stop_event and join.
        while self._worker.is_alive():
            now = self._time()
            remaining = deadline - now
            if remaining <= 0:
                break
            self._worker.join(timeout=min(remaining, 0.5))
            if self._all_submissions_done():
                break
        # Hard cutoff.
        with self._cond:
            self._stop_event.set()
            self._cond.notify_all()
        # Final join with grace.
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)
        self._worker = None

    def _all_submissions_done(self) -> bool:
        with self._cond:
            return not any(
                it.priority == UploadPriority.SUBMISSION
                for it in self._items
            )

    # ---- enqueue + backpressure ---------------------------------------

    def enqueue(
        self,
        local_path: Path | str,
        key: str,
        priority: UploadPriority | int,
        *,
        on_complete: Optional[Callable[[bool, UploadItem], None]] = None,
        is_dir: bool = False,
    ) -> bool:
        """Non-blocking. Returns True if accepted, False if dropped."""
        priority = int(priority)
        with self._cond:
            if self._stop_event.is_set():
                # Hard-stopped — refuse everything.
                self._dropped_total += 1
                log.warning("uploader stopped; dropping enqueue (%s)", key)
                return False
            self._seq_counter += 1
            item = UploadItem(
                priority=priority,
                seq=self._seq_counter,
                local_path=Path(local_path),
                key=key,
                is_dir=is_dir,
                on_complete=on_complete,
                enqueued_at=self._time(),
            )
            if not self._make_room_for(item):
                self._dropped_total += 1
                log.warning(
                    "uploader at capacity and no eligible eviction; "
                    "dropping priority=%d key=%s",
                    priority, key,
                )
                if on_complete is not None:
                    # Fire callback with success=False so caller can
                    # know the item was dropped.
                    self._safe_callback(on_complete, False, item,
                                         "queue_full_dropped")
                return False
            bisect.insort(self._items, item, key=lambda it: it.sort_key)
            self._cond.notify()
            return True

    def enqueue_dir(
        self,
        local_dir: Path | str,
        key_prefix: str,
        priority: UploadPriority | int,
        *,
        on_complete: Optional[Callable[[bool, UploadItem], None]] = None,
    ) -> bool:
        return self.enqueue(local_dir, key_prefix, priority,
                            on_complete=on_complete, is_dir=True)

    def _make_room_for(self, incoming: UploadItem) -> bool:
        """Apply backpressure rules. Caller holds self._cond."""
        if len(self._items) < self.queue_max_size:
            return True

        # SUBMISSION: never dropped. Evict tail-most lowest-priority item
        # (highest sort_key). If queue is 100% SUBMISSION, fail and let
        # caller drop the incoming (pathological state — log it).
        if incoming.priority == UploadPriority.SUBMISSION:
            evictable = self._find_evictable(min_priority_value=incoming.priority + 1)
            if evictable is None:
                log.error(
                    "uploader queue is 100%% SUBMISSION items at capacity %d; "
                    "cannot enqueue incoming SUBMISSION %s",
                    self.queue_max_size, incoming.key,
                )
                return False
            self._evict(evictable, "made_room_for_submission")
            return True

        # FULL_CHECKPOINT: evict a LOG if any; else drop incoming.
        if incoming.priority == UploadPriority.FULL_CHECKPOINT:
            evictable = self._find_evictable(
                min_priority_value=UploadPriority.LOG,
            )
            if evictable is None:
                return False
            self._evict(evictable, "made_room_for_full_checkpoint")
            return True

        # LOG: at capacity -> drop incoming (lowest priority).
        return False

    def _find_evictable(self, *, min_priority_value: int) -> Optional[UploadItem]:
        """Find tail-most item with priority >= min_priority_value
        (i.e., LOWER importance than incoming). Returns None if no such
        item exists. Caller holds lock."""
        for it in reversed(self._items):
            if it.priority >= min_priority_value:
                return it
        return None

    def _evict(self, item: UploadItem, reason: str) -> None:
        self._items.remove(item)
        self._dropped_total += 1
        log.info("uploader evicted item key=%s priority=%d reason=%s",
                 item.key, item.priority, reason)
        if item.on_complete is not None:
            self._safe_callback(item.on_complete, False, item, reason)

    # ---- worker loop ---------------------------------------------------

    def _worker_loop(self) -> None:
        """Daemon worker. Consumes the queue per priority+retry order."""
        while True:
            with self._cond:
                if self._stop_event.is_set():
                    return
                # If stop deadline set and submissions all done, exit.
                if self._stop_deadline is not None:
                    if self._all_submissions_done_unlocked():
                        return
                    if self._time() >= self._stop_deadline:
                        return
                item, sleep_for = self._next_ready_or_sleep()
                if item is None:
                    if sleep_for is None:
                        self._cond.wait(timeout=1.0)
                    else:
                        self._cond.wait(timeout=sleep_for)
                    continue
                # Remove from queue while holding lock.
                self._items.remove(item)

            # Released lock — perform upload.
            self._process_item(item)

    def _all_submissions_done_unlocked(self) -> bool:
        return not any(
            it.priority == UploadPriority.SUBMISSION
            for it in self._items
        )

    def _next_ready_or_sleep(self) -> tuple[Optional[UploadItem], Optional[float]]:
        """Caller holds lock. Returns (next_ready_item, None) if
        immediately processable, or (None, sleep_for_seconds) if
        we should wait for a retry deadline. (None, None) if queue
        is empty."""
        if not self._items:
            return None, None
        now = self._time()
        # Walk in priority order; pick first whose retry window has elapsed.
        for it in self._items:
            if it.next_retry_at <= now:
                return it, None
        # All items are in retry-wait. Sleep until earliest deadline.
        soonest = min(it.next_retry_at for it in self._items)
        return None, max(0.0, soonest - now)

    def _process_item(self, item: UploadItem) -> None:
        """Attempt one upload of `item`. Either completes (success or
        permanent failure) or re-enqueues for retry."""
        item.attempts += 1
        try:
            if item.is_dir:
                ok_count, fail_count = self.transport.sync_dir(
                    item.local_path, item.key,
                )
                ok = (fail_count == 0 and ok_count >= 0)
            else:
                ok = self.transport.sync_file(item.local_path, item.key)
        except Exception as e:
            log.warning("transport raised %s on %s; treating as transient",
                        type(e).__name__, item.key)
            ok = False
            item.last_error = f"{type(e).__name__}: {e}"

        if ok:
            self._on_success(item)
            return

        # Failure path: retry until max_attempts.
        if item.attempts >= self.max_attempts:
            self._on_permanent_failure(item)
            return
        backoff = compute_backoff_seconds(item.attempts)
        item.next_retry_at = self._time() + backoff
        log.info("upload attempt %d/%d failed for %s; retry in %.1fs",
                 item.attempts, self.max_attempts, item.key, backoff)
        with self._cond:
            bisect.insort(self._items, item, key=lambda it: it.sort_key)
            self._cond.notify_all()

    def _on_success(self, item: UploadItem) -> None:
        self._write_marker(item)
        with self._cond:
            self._completed_total += 1
            self._cond.notify_all()
        if item.on_complete is not None:
            self._safe_callback(item.on_complete, True, item, None)

    def _on_permanent_failure(self, item: UploadItem) -> None:
        log.error("upload PERMANENTLY failed after %d attempts: %s (last: %s)",
                  item.attempts, item.key, item.last_error)
        with self._cond:
            self._failed_total += 1
            self._last_error = item.last_error
            self._cond.notify_all()
        if item.on_complete is not None:
            self._safe_callback(item.on_complete, False, item,
                                "max_attempts_exceeded")

    @staticmethod
    def _write_marker(item: UploadItem) -> None:
        """Write the .r2_uploaded marker next to the local artifact.
        Best-effort; failure to write the marker does not invalidate
        the upload."""
        try:
            target = item.local_path
            if item.is_dir:
                marker = target / UPLOAD_MARKER_NAME
            else:
                marker = target.parent / UPLOAD_MARKER_NAME
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(item.key + "\n")
        except Exception as e:
            log.warning("marker write failed for %s: %s", item.key, e)

    @staticmethod
    def _safe_callback(cb: Callable, success: bool, item: UploadItem,
                       reason: Optional[str]) -> None:
        try:
            cb(success, item)
        except Exception as e:
            log.warning("on_complete callback raised %s for %s; continuing",
                        type(e).__name__, item.key)

    # ---- introspection -----------------------------------------------

    def pending_count(self) -> int:
        with self._cond:
            return len(self._items)

    def telemetry(self) -> UploaderTelemetry:
        with self._cond:
            by_priority: dict = {}
            for it in self._items:
                by_priority[it.priority] = by_priority.get(it.priority, 0) + 1
            return UploaderTelemetry(
                pending_count=len(self._items),
                completed_total=self._completed_total,
                failed_total=self._failed_total,
                dropped_total=self._dropped_total,
                last_error=self._last_error,
                by_priority_pending=by_priority,
            )

    # ---- testing surface -----------------------------------------------

    def process_one_pending(self) -> Optional[UploadItem]:
        """Synchronous test escape: pop the next ready item and process
        it. Returns the item handled (after processing) or None if no
        item was ready. Used in tests for deterministic single-step
        execution without spawning the worker thread."""
        with self._cond:
            item, _ = self._next_ready_or_sleep()
            if item is None:
                return None
            self._items.remove(item)
        self._process_item(item)
        return item
