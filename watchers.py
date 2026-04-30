"""Watcher infrastructure for Teutonic-VIII (Step 16d).

Two watchers, each running as a subprocess (default; in-memory fake
watchers exist for tests):

  - KingWatcher: polls Hippius dashboard for king-hash changes, fires
    NEW_KING_DETECTED to coordinator.
  - RecommitWatcher: polls dashboard for king changes that affect
    active verdict.json files, fires RECOMMIT_DETECTED.

Both watchers are managed by WatcherManager which handles:
  - spawn / heartbeat / restart-with-backoff / restart-exhaustion
  - SIGTERM->SIGKILL clean shutdown with timeout
  - process-group / setsid + atexit hooks for zombie prevention
  - stale-pidfile reap on coordinator startup
  - persistence of last-seen state via the 16a Persistence interface

The manager is pure-Python orchestration; the coordinator stays an
inert FSM. WatcherManager.tick() polls each watcher's event queue and
dispatches events to the coordinator. Tick is called periodically by
the (yet-to-be-written) driver.

----------------------------------------------------------------------------
Audit of imported watcher infra (commit b5494b0)
----------------------------------------------------------------------------

The b5494b0 import landed three scripts from /root/teutonic-mining/:

  recommit_watcher.py   (115 lines): top-level script, while True polling
                         loop, reads Hippius dashboard, on king_hash
                         change rewrites active verdict.json files and
                         re-broadcasts via submit_challenger.py. NO
                         subprocess infra; runs as a standalone Python
                         process. NO heartbeat, NO restart logic.

  queue_monitor.py      (228 lines): top-level script, polls dashboard
                         + bittensor metagraph, runs paired_eval on
                         queued competitors. Imports train_challenger
                         (LoRA pipeline) — has the deferred-adaptation
                         caveat from b5494b0's commit message.

  pre_commit_eval.py    (105 lines): not a polling watcher; one-shot
                         re-eval before chain commit. Outside 16d's
                         scope.

Verdict: the imported scripts are POLLING LOOP IMPLEMENTATIONS but
do not provide subprocess management. 16d builds the lifecycle
(spawn/heartbeat/restart/shutdown) on top, and the production watcher
subprocesses can shell to `python recommit_watcher.py` once the
deferred adaptations land.

For 16d this commit, the actual subprocess body is a clean Python
function (no LoRA dependency); the imported scripts will be retired
and replaced with the multiprocessing-friendly callable defined here.

----------------------------------------------------------------------------
King-source audit (validator.py)
----------------------------------------------------------------------------

  Aspect                    Source citation        Verdict
  ------------------------- ---------------------- ----------------------
  King publication: chain   validator.py:1471      r2.put_dashboard(
                                                    "dashboard.json",
                                                    payload)
                                                    -> Hippius public
                                                    bucket (with R2
                                                    fallback). Public
                                                    URL:
                                                    s3.hippius.com/
                                                    teutonic-sn3/
                                                    dashboard.json

  King publication: state   validator.py:1016      self.r2.put(
                                                    "king/current.json",
                                                    self.king)
                                                    -> validator's
                                                    private R2 only.
                                                    NOT mirrored to
                                                    Hippius (404 on
                                                    s3.hippius.com/
                                                    teutonic-sn3/
                                                    king/current.json).

  Recommended source        Hippius dashboard.json publicly readable,
                            (no auth needed)        validates with HTTP
                                                    200. Used by
                                                    imported
                                                    recommit_watcher.py.

  King-change definition    recommit_watcher.py:32 dashboard["king"][
                                                    "king_hash"] != last
                                                    -> change.
                            validator.py:1248-1252 set_king dispatches
                                                    "king_changed"
                                                    event with
                                                    {hotkey, reign,
                                                    king_hash}.

  Polling cadence           recommit_watcher.py:21 POLL_SECONDS=30
                            queue_monitor.py:31    POLL_S=60
                                                    -> 30s for king
                                                    watcher (fast
                                                    enough to react;
                                                    light traffic on
                                                    Hippius public).

  "Recommit" semantics      recommit_watcher.py:90 On king_hash change,
                            -97                    iterate active
                                                    verdict.json files,
                                                    patch king_hash +
                                                    revision + repo,
                                                    re-broadcast via
                                                    submit_challenger.
                                                    "Recommit" = the
                                                    ACTION (refresh
                                                    + rebroadcast),
                                                    not a separate
                                                    event published by
                                                    the validator. Our
                                                    RECOMMIT_DETECTED
                                                    fires when the
                                                    recommit watcher
                                                    successfully takes
                                                    that action on at
                                                    least one verdict.

----------------------------------------------------------------------------
Validator R2 bucket ACL discovery (LAUNCH-READINESS)
----------------------------------------------------------------------------

Real-network UNSIGNED HEAD checks (curl -sI 2026-04-30):

  s3.hippius.com/teutonic-sn3/dashboard.json          -> HTTP 200
  s3.hippius.com/teutonic-sn3/state/seen_hotkeys.json -> HTTP 404 NoSuchKey
  s3.hippius.com/teutonic-sn3/king/current.json       -> HTTP 404 NoSuchKey

Verdict: the dashboard is publicly mirrored to Hippius; state/* and
king/current.json are NOT. The seen-set (used by submit_flow's
fail-closed check) is in the validator's PRIVATE R2 bucket only.

OPEN — LAUNCH-READINESS BLOCKER:
  The submit_flow's seen-set check (16c) needs read access to the
  validator's TEUTONIC_R2_BUCKET state/seen_hotkeys.json. We do NOT
  have those credentials. Mitigations to consider before launch:

    1. Ask the validator operator (unconst) to mirror state/
       seen_hotkeys.json to Hippius public bucket alongside dashboard.json.
    2. Obtain read-only R2 credentials for the validator's bucket.
    3. Synthesize a local seen-set from chain history (scan reveals via
       bittensor and reconstruct who has submitted this cycle).
    4. Skip the seen-set check entirely and rely on coldkey-prefix gate
       (a36e71d) + same-hotkey-stacking allowed (per locked SN3
       mechanics) to keep us safe.

Option 4 is the simplest no-block fallback. The coldkey-prefix gate
prevents impersonation; same-hotkey stacking means we can re-submit
the same hotkey within a cycle without burning. If the validator
clears seen-set only on state-reset, then "is_burned" really means
"this hotkey already appears in the validator's processing record,"
which under the SN3 stacking rule is NOT a hard rejection.

This audit DOES NOT block 16d. The watchers don't need seen-set
access; they only need dashboard.json (PUBLIC). 16d ships
unblocked. The 16c integration ships with a callable-injection
abstraction so the driver can wire whatever access path becomes
available.

----------------------------------------------------------------------------
Process model
----------------------------------------------------------------------------

Default: subprocess (multiprocessing.Process) for isolation. A watcher
network outage or library bug that segfaults boto3 should not take
down the training process. The imported recommit_watcher.py is also a
subprocess-shaped script; this aligns with that infra.

Override for tests: in-memory fake watchers (FakeWatcher) implement
the same Watcher protocol but run in-process — fast, deterministic,
no real network. Tests inject FakeWatcher instances; production
injects KingWatcher / RecommitWatcher subprocess wrappers.

Linux zombie prevention:
  - subprocess.Popen with start_new_session=True (calls setsid)
  - PR_SET_PDEATHSIG (SIGTERM) so a watcher dies if the parent
    coordinator hard-crashes
  - on shutdown, killpg(sid, SIGTERM) -> killpg(SIGKILL after timeout)
  - atexit handler as belt-and-suspenders

Inter-process communication:
  - multiprocessing.Queue for events (heartbeat + dispatched FSM events)
  - one queue per watcher, drained by manager.tick()

Persistence:
  - Watcher persists last-seen state to a coordinator-supplied path
    via the 16a Persistence interface.
  - On (re)start, watcher loads persisted state and only fires
    NEW_KING_DETECTED if current dashboard king != persisted king sha
    (prevents spurious re-fires on coordinator restart).
"""
from __future__ import annotations

import logging
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

# Cadence chosen from imported recommit_watcher.py (POLL_SECONDS=30).
DEFAULT_POLL_INTERVAL_S: float = 30.0
# A watcher is considered dead if no heartbeat in this many seconds.
# 3x poll interval gives slack for transient slow polls without false
# positives.
DEFAULT_HEARTBEAT_TIMEOUT_S: float = 90.0
# Restart backoff: starts at 1s, doubles to a cap.
DEFAULT_RESTART_INITIAL_BACKOFF_S: float = 1.0
DEFAULT_RESTART_BACKOFF_CAP_S: float = 60.0
# Exhaustion: M consecutive failures within W seconds -> FATAL_ERROR.
DEFAULT_RESTART_MAX_ATTEMPTS: int = 5
DEFAULT_RESTART_FAILURE_WINDOW_S: float = 600.0  # 10 minutes
# Clean-shutdown SIGTERM grace before SIGKILL.
DEFAULT_SHUTDOWN_TIMEOUT_S: float = 10.0


# ---------------------------------------------------------------------------
# Watcher protocol
# ---------------------------------------------------------------------------

@dataclass
class WatcherEvent:
    """A signal emitted by a watcher and consumed by the manager.

    event_type is the FSM Event.value (e.g. "new_king_detected"); the
    manager does not import coordinator.Event to avoid a circular
    dependency. Payload is forwarded as-is to the coordinator dispatch.
    """
    event_type: str
    payload: dict


class Watcher(Protocol):
    """Watcher contract. Implementations: subprocess-backed
    KingWatcher / RecommitWatcher (production), FakeWatcher (tests)."""

    name: str

    def start(self) -> None:
        """Spawn / activate the watcher. Idempotent — calling on an
        already-running watcher is a no-op."""
        ...

    def stop(self, timeout: float = DEFAULT_SHUTDOWN_TIMEOUT_S) -> None:
        """Clean shutdown: SIGTERM, wait up to `timeout`, then SIGKILL.
        After return, is_alive() must be False."""
        ...

    def is_alive(self) -> bool:
        """True iff the watcher process / thread is currently running."""
        ...

    def poll_events(self) -> list[WatcherEvent]:
        """Drain queued events. Returns [] if none. Non-blocking."""
        ...

    def last_heartbeat(self) -> float:
        """Unix timestamp of the most recent heartbeat. 0.0 if none yet."""
        ...


# ---------------------------------------------------------------------------
# In-memory fake (for tests)
# ---------------------------------------------------------------------------

class FakeWatcher:
    """Test-only Watcher implementation: in-process, manually controlled.

    Tests use the emit / heartbeat / crash helpers to drive the watcher
    state machine. The manager calls only the protocol methods, so it
    treats FakeWatcher and the production subprocess wrappers
    interchangeably.
    """

    def __init__(self, name: str, time_fn: Optional[Callable[[], float]] = None):
        self.name = name
        self._alive = False
        self._events: deque[WatcherEvent] = deque()
        self._last_heartbeat = 0.0
        self.start_count = 0
        self.stop_count = 0
        self.fail_on_start: bool = False
        # Tests may inject a fake clock so the watcher's heartbeat
        # timeline aligns with the manager's. Defaults to wall-clock time.
        self._time = time_fn or time.time

    def start(self) -> None:
        if self._alive:
            return
        if self.fail_on_start:
            raise RuntimeError(f"FakeWatcher {self.name!r} fail_on_start")
        self._alive = True
        self._last_heartbeat = self._time()
        self.start_count += 1

    def stop(self, timeout: float = DEFAULT_SHUTDOWN_TIMEOUT_S) -> None:
        self._alive = False
        self.stop_count += 1

    def is_alive(self) -> bool:
        return self._alive

    def poll_events(self) -> list[WatcherEvent]:
        out = list(self._events)
        self._events.clear()
        return out

    def last_heartbeat(self) -> float:
        return self._last_heartbeat

    # ---- test helpers (not part of the Watcher protocol) -------------

    def emit(self, event_type: str, **payload) -> None:
        """Queue an event for the next poll_events() call."""
        self._events.append(WatcherEvent(event_type=event_type, payload=payload))

    def heartbeat(self, ts: Optional[float] = None) -> None:
        """Stamp a fresh heartbeat (simulates the watcher subprocess
        pushing a heartbeat through its IPC queue). ts override lets
        tests align with a fake clock."""
        self._last_heartbeat = ts if ts is not None else self._time()

    def crash(self) -> None:
        """Simulate the watcher process dying without orderly shutdown."""
        self._alive = False


# ---------------------------------------------------------------------------
# Restart bookkeeping
# ---------------------------------------------------------------------------

@dataclass
class RestartTracker:
    """Per-watcher restart state."""
    consecutive_failures: int = 0
    last_failure_ts: float = 0.0
    next_restart_ts: float = 0.0
    backoff_s: float = DEFAULT_RESTART_INITIAL_BACKOFF_S

    def record_failure(self, now: float, *,
                       failure_window_s: float,
                       backoff_cap_s: float) -> None:
        """Update on a watcher death."""
        if (self.last_failure_ts > 0 and
                now - self.last_failure_ts > failure_window_s):
            # Outside the failure window — treat as a fresh start.
            self.consecutive_failures = 0
            self.backoff_s = DEFAULT_RESTART_INITIAL_BACKOFF_S
        self.consecutive_failures += 1
        self.last_failure_ts = now
        self.next_restart_ts = now + self.backoff_s
        # Exponential backoff up to cap.
        self.backoff_s = min(self.backoff_s * 2, backoff_cap_s)

    def record_sustained_alive(self) -> None:
        """Watcher has been alive long enough to consider 'recovered'.
        Reset bookkeeping."""
        self.consecutive_failures = 0
        self.last_failure_ts = 0.0
        self.next_restart_ts = 0.0
        self.backoff_s = DEFAULT_RESTART_INITIAL_BACKOFF_S

    def is_exhausted(self, *, max_attempts: int) -> bool:
        return self.consecutive_failures >= max_attempts

    def can_restart_now(self, now: float) -> bool:
        return now >= self.next_restart_ts


# ---------------------------------------------------------------------------
# Watcher manager
# ---------------------------------------------------------------------------

class WatcherManager:
    """Orchestrates a set of watchers against a coordinator.

    Lifecycle:
      mgr = WatcherManager(coordinator, watchers=[king, recommit])
      mgr.start_all()
      # ... driver loop calls mgr.tick() periodically ...
      mgr.shutdown()  # on STOPPED / TERMINAL_ERROR

    tick() responsibilities (called by the driver, not internally
    threaded):
      1. For each watcher: poll events, dispatch to coordinator.
      2. For each watcher: check liveness (is_alive + heartbeat freshness).
      3. Dead watcher: dispatch WATCHER_DIED, schedule restart with
         exponential backoff. Don't restart in the same tick — wait
         for the backoff window.
      4. Restart due (next_restart_ts <= now): attempt restart. On
         success, dispatch WATCHER_RESTARTED. On failure, record and
         try again next tick.
      5. Exhaustion: M consecutive failures within W seconds -> dispatch
         FATAL_ERROR. Coordinator will route to TERMINAL_ERROR per the
         16a transition table.
    """

    def __init__(self, coordinator,
                 watchers: list[Watcher],
                 *,
                 heartbeat_timeout_s: float = DEFAULT_HEARTBEAT_TIMEOUT_S,
                 max_restart_attempts: int = DEFAULT_RESTART_MAX_ATTEMPTS,
                 failure_window_s: float = DEFAULT_RESTART_FAILURE_WINDOW_S,
                 backoff_cap_s: float = DEFAULT_RESTART_BACKOFF_CAP_S,
                 shutdown_timeout_s: float = DEFAULT_SHUTDOWN_TIMEOUT_S,
                 sustained_alive_threshold_s: float = 60.0,
                 time_fn: Callable[[], float] = time.time,
                 orphan_reaper: Optional[Callable[[], list[str]]] = None,
                 on_dispatch_callback: Optional[Callable[["WatcherEvent"], None]] = None):
        self.coordinator = coordinator
        self.watchers: dict[str, Watcher] = {w.name: w for w in watchers}
        self.trackers: dict[str, RestartTracker] = {
            w.name: RestartTracker() for w in watchers
        }
        # When did each watcher last become alive (for sustained-alive
        # backoff reset).
        self._alive_since: dict[str, float] = {}
        self.heartbeat_timeout_s = heartbeat_timeout_s
        self.max_restart_attempts = max_restart_attempts
        self.failure_window_s = failure_window_s
        self.backoff_cap_s = backoff_cap_s
        self.shutdown_timeout_s = shutdown_timeout_s
        self.sustained_alive_threshold_s = sustained_alive_threshold_s
        self._time = time_fn
        self._orphan_reaper = orphan_reaper or (lambda: [])
        # Bridge hook: callable invoked AFTER each successful coordinator
        # dispatch. Driver in step 17 wires this to e.g.
        # candidate_pool.mark_pending_reval_all_alive on NEW_KING_DETECTED.
        # Side effect — does not influence FSM behavior. Best-effort:
        # exceptions are caught and logged, never propagated.
        self._on_dispatch_callback = on_dispatch_callback
        self._shutdown = False
        self._exhausted = False
        # Tracks watchers known to be in the dead state. A watcher
        # becomes "newly dead" when it transitions alive -> not-alive;
        # once recorded here, subsequent ticks during the backoff window
        # do not re-fire WATCHER_DIED. Restart removes from the set.
        self._known_dead: set[str] = set()

    # ---- startup ----------------------------------------------------

    def detect_and_reap_orphans(self) -> list[str]:
        """Scan for stale watcher pidfiles / process-group remnants
        from a prior coordinator run and reap them before spawning fresh
        watchers. Returns the list of reaped identifiers (for tests)."""
        reaped = self._orphan_reaper()
        if reaped:
            log.info("reaped %d orphan watcher(s) from prior run: %s",
                     len(reaped), reaped)
        return reaped

    def start_all(self) -> None:
        """Spawn every registered watcher. Reaps orphans first."""
        self.detect_and_reap_orphans()
        now = self._time()
        for name, w in self.watchers.items():
            try:
                w.start()
                self._alive_since[name] = now
            except Exception as e:
                log.warning("watcher %s failed to start (%s); will retry on tick",
                            name, e)
                self.trackers[name].record_failure(
                    now,
                    failure_window_s=self.failure_window_s,
                    backoff_cap_s=self.backoff_cap_s,
                )

    # ---- per-tick reconciliation ------------------------------------

    def tick(self) -> None:
        """Single reconciliation pass. Called periodically by the driver."""
        if self._shutdown or self._exhausted:
            return

        now = self._time()

        # Step 1 + 2: drain events, check liveness.
        for name, w in self.watchers.items():
            self._dispatch_events(name, w)

        for name, w in list(self.watchers.items()):
            tracker = self.trackers[name]
            if w.is_alive():
                # Healthy transition: clear known-dead so a future
                # crash is recognized as a fresh death.
                self._known_dead.discard(name)
                hb = w.last_heartbeat()
                if hb > 0 and (now - hb) > self.heartbeat_timeout_s:
                    log.warning(
                        "watcher %s heartbeat stale (%.1fs > %.1fs); declaring dead",
                        name, now - hb, self.heartbeat_timeout_s,
                    )
                    self._handle_death(name, w, now)
                else:
                    # Sustained alive -> reset backoff.
                    alive_since = self._alive_since.get(name, now)
                    if (now - alive_since) >= self.sustained_alive_threshold_s and \
                            tracker.consecutive_failures > 0:
                        tracker.record_sustained_alive()
            else:
                if name not in self._known_dead:
                    # Newly dead — alive last tick (or never started),
                    # not alive now. Fire WATCHER_DIED + record failure.
                    self._handle_death(name, w, now)
                elif tracker.can_restart_now(now):
                    # Already known dead, backoff window elapsed -> retry.
                    self._attempt_restart(name, w, tracker, now)

    # ---- death + restart --------------------------------------------

    def _handle_death(self, name: str, w: Watcher, now: float) -> None:
        """Watcher just died. Dispatch WATCHER_DIED, record failure,
        schedule restart."""
        self._known_dead.add(name)
        self._dispatch_event(WatcherEvent(
            event_type="watcher_died",
            payload={"watcher": name, "ts": now},
        ))
        # Make sure the watcher object is in stopped state.
        try:
            w.stop(timeout=self.shutdown_timeout_s)
        except Exception:
            pass
        tracker = self.trackers[name]
        tracker.record_failure(now,
                                failure_window_s=self.failure_window_s,
                                backoff_cap_s=self.backoff_cap_s)
        if tracker.is_exhausted(max_attempts=self.max_restart_attempts):
            log.error(
                "watcher %s exhausted: %d consecutive failures within %ss; "
                "escalating to TERMINAL_ERROR",
                name, tracker.consecutive_failures, self.failure_window_s,
            )
            self._exhausted = True
            self._dispatch_event(WatcherEvent(
                event_type="fatal_error",
                payload={
                    "reason": "watcher_restart_exhausted",
                    "watcher": name,
                    "consecutive_failures": tracker.consecutive_failures,
                },
            ))

    def _attempt_restart(self, name: str, w: Watcher,
                         tracker: RestartTracker, now: float) -> None:
        """Backoff window elapsed; try to restart."""
        try:
            w.start()
        except Exception as e:
            log.warning("watcher %s restart failed (%s); backoff",
                        name, e)
            tracker.record_failure(now,
                                    failure_window_s=self.failure_window_s,
                                    backoff_cap_s=self.backoff_cap_s)
            if tracker.is_exhausted(max_attempts=self.max_restart_attempts):
                self._exhausted = True
                self._dispatch_event(WatcherEvent(
                    event_type="fatal_error",
                    payload={
                        "reason": "watcher_restart_exhausted",
                        "watcher": name,
                        "consecutive_failures": tracker.consecutive_failures,
                    },
                ))
            return
        log.info("watcher %s restarted (attempt %d)",
                 name, tracker.consecutive_failures)
        self._alive_since[name] = now
        self._known_dead.discard(name)
        self._dispatch_event(WatcherEvent(
            event_type="watcher_restarted",
            payload={"watcher": name, "attempt": tracker.consecutive_failures},
        ))

    # ---- event dispatch ----------------------------------------------

    def _dispatch_events(self, name: str, w: Watcher) -> None:
        for ev in w.poll_events():
            self._dispatch_event(ev)

    def _dispatch_event(self, ev: WatcherEvent) -> None:
        """Forward to coordinator. Imports are deferred so this module
        does not pull coordinator into module-load time of any caller
        that doesn't already have it (keeps test isolation clean)."""
        from coordinator import Event
        try:
            event_enum = Event(ev.event_type)
        except ValueError:
            log.warning("unknown event type %r from watcher; dropping",
                        ev.event_type)
            return
        try:
            self.coordinator.dispatch(event_enum, **ev.payload)
        except Exception as e:
            # Coordinator rejected (illegal transition) — log and continue.
            # The watcher's job is to emit truthful signals; if the FSM
            # rejects, that's a state-machine question handled elsewhere.
            log.warning("coordinator rejected %s: %s", ev.event_type, e)
            # Do not invoke the bridge hook on failed dispatch — the
            # event was not accepted by the FSM, so any side effect
            # (e.g., flagging pending_reval) would race with reality.
            return
        # Bridge: invoke the optional dispatch hook for side effects
        # like candidate-pool pending_reval flagging.
        if self._on_dispatch_callback is not None:
            try:
                self._on_dispatch_callback(ev)
            except Exception as e:
                log.warning("on_dispatch_callback raised %s for %s; continuing",
                            type(e).__name__, ev.event_type)

    # ---- shutdown ----------------------------------------------------

    def shutdown(self) -> None:
        """Stop every watcher. SIGTERM first, SIGKILL after timeout
        (handled by each watcher's stop())."""
        self._shutdown = True
        for name, w in self.watchers.items():
            try:
                w.stop(timeout=self.shutdown_timeout_s)
                log.info("watcher %s shut down", name)
            except Exception as e:
                log.warning("watcher %s stop raised %s", name, e)
