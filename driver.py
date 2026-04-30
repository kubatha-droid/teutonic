"""Integration driver for Teutonic-VIII (Step 17).

Stitches the prep-cycle modules (16a coordinator + 16d watchers + 16b
eval gate + 16c submit flow + 16e swap decision + bridge candidate pool
+ 16f background uploader + operator gates + schedule + morning review)
into a single integration surface that train_v1.py calls.

Train_v1's training-loop body remains unchanged. The driver exposes
five entry points that train_v1 calls at well-defined cadence sites:

  startup(...)                 -> RunContext     [main(), once]
  handle_full_checkpoint(ctx)                    [every full_every_tokens]
  handle_eval_cadence(ctx, ...)                  [every submission_every_tokens]
  handle_submission_pending(ctx)                 [when SUBMISSION_PENDING]
  shutdown(ctx, timeout_s)                       [exit]

Plus periodic helpers:
  update_morning_review(ctx)                     [after candidate-affecting events]
  write_heartbeat(ctx)                           [every N tokens]

Inert isolation:
  - Does NOT import train_v1 (train_v1 imports driver, not the reverse).
  - Does NOT expose GATE_KEYS / ARCH_INVARIANTS.
"""
from __future__ import annotations

import logging
import os
import signal as _signal
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from candidate_pool import (
    CANDIDATE_THRESHOLD,
    CandidatePool,
)
from coordinator import Coordinator, Event, State
from hotkey_ready import (
    HOTKEY_READY_SIGNAL,
    HotkeyReadyOutcome,
    consume_hotkey_ready_signal,
)
from morning_review import EventEntry, RunStatus, render_morning_review
from operator_gates import (
    FirstSubmitGateOutcome,
    check_first_submit_gate,
)
from r2_background_uploader import R2BackgroundUploader, UploadPriority
from reval_orchestrator import run_reval_at_checkpoint
from watchers import WatcherEvent, WatcherManager

log = logging.getLogger("driver")


# Marker file the driver writes when shutdown is requested via signal.
REQUEST_STOP_SIGNAL = "REQUEST_STOP"
HEARTBEAT_FILE = "heartbeat.json"
MORNING_REVIEW_FILE = "MORNING_REVIEW.md"


# ---------------------------------------------------------------------------
# Run context (passed back into every entry point)
# ---------------------------------------------------------------------------

@dataclass
class RunContext:
    coordinator: Coordinator
    pool: CandidatePool
    uploader: R2BackgroundUploader
    watcher_manager: Optional[WatcherManager]
    signal_dir: Path
    run_dir: Path
    run_name: str
    total_tokens: int
    full_every_tokens: int
    submission_every_tokens: int
    candidate_threshold: float = CANDIDATE_THRESHOLD
    # Mutable run-state.
    current_king_repo: str = ""
    current_king_hash: str = ""
    current_king_nll: float = 0.0
    current_king_accepted_at: str = ""
    tokens_consumed: int = 0
    recent_events: list = field(default_factory=list)

    @property
    def stop_requested(self) -> bool:
        return (self.signal_dir / REQUEST_STOP_SIGNAL).exists()


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------

def startup(
    *,
    run_dir: Path,
    run_name: str,
    signal_dir: Path,
    persistence,
    r2_transport,
    watchers: Optional[list] = None,
    full_every_tokens: int,
    submission_every_tokens: int,
    total_tokens: int,
    candidate_threshold: float = CANDIDATE_THRESHOLD,
    uploader_queue_size: int = 128,
) -> RunContext:
    """Construct and start every subsystem. Returns a RunContext that
    train_v1's main() carries through the run.

    Order:
      1. Coordinator (FSM) — created, restored from persistence if present.
         If no snapshot, dispatches INITIALIZED to enter TRAINING state.
      2. CandidatePool — restored from coordinator.candidate_pool_snapshot.
      3. R2BackgroundUploader — started.
      4. WatcherManager — wired with on_dispatch_callback that flags
         pending_reval on alive candidates when NEW_KING_DETECTED fires.
      5. Signals dir created if absent.
    """
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    Path(signal_dir).mkdir(parents=True, exist_ok=True)

    coordinator = Coordinator(persistence=persistence)
    restored = coordinator.restore()
    if not restored:
        coordinator.dispatch(Event.INITIALIZED)
        log.info("driver startup: no prior snapshot; entering TRAINING fresh")
    else:
        log.info("driver startup: restored coordinator at state=%s",
                 coordinator.state.value)

    pool = CandidatePool.deserialize(coordinator.candidate_pool_snapshot)

    uploader = R2BackgroundUploader(r2_transport, queue_max_size=uploader_queue_size)
    uploader.start()

    watcher_manager: Optional[WatcherManager] = None
    if watchers:
        def _on_watcher_dispatch(ev: WatcherEvent) -> None:
            if ev.event_type == "new_king_detected":
                king_hash = ev.payload.get("king_hash", "")
                if king_hash:
                    pool.mark_pending_reval_all_alive(king_hash)
                    coordinator.set_candidate_pool_snapshot(pool.serialize())
        watcher_manager = WatcherManager(
            coordinator=coordinator,
            watchers=watchers,
            on_dispatch_callback=_on_watcher_dispatch,
        )
        watcher_manager.start_all()

    return RunContext(
        coordinator=coordinator,
        pool=pool,
        uploader=uploader,
        watcher_manager=watcher_manager,
        signal_dir=Path(signal_dir),
        run_dir=Path(run_dir),
        run_name=run_name,
        total_tokens=total_tokens,
        full_every_tokens=full_every_tokens,
        submission_every_tokens=submission_every_tokens,
        candidate_threshold=candidate_threshold,
    )


# ---------------------------------------------------------------------------
# King metadata update (driver-side, not via FSM)
# ---------------------------------------------------------------------------

def note_king_change(
    ctx: RunContext,
    *,
    king_repo: str,
    king_hash: str,
    king_nll: float,
    accepted_at: str,
) -> None:
    """Update king metadata on the context. Called by the driver's king-
    monitor loop alongside the watcher's coordinator dispatch."""
    ctx.current_king_repo = king_repo
    ctx.current_king_hash = king_hash
    ctx.current_king_nll = king_nll
    ctx.current_king_accepted_at = accepted_at
    ctx.recent_events.append(EventEntry(
        ts=accepted_at,
        description=f"NEW KING — {king_repo} (NLL {king_nll:.2f})",
    ))


# ---------------------------------------------------------------------------
# Cadence: full checkpoint
# ---------------------------------------------------------------------------

def handle_full_checkpoint(
    ctx: RunContext,
    *,
    save_fn: Callable[[], None],
    free_training_state_fn: Callable[[], None],
    load_king_fn: Callable[[], Any],
    free_king_fn: Callable[[Any], None],
    download_candidate_fn: Callable[[str, Path], bool],
    load_candidate_fn: Callable[[Path], Any],
    free_candidate_fn: Callable[[Any], None],
    eval_pair_fn: Callable[[Any, Any], tuple[float, float]],
    restore_training_state_fn: Callable[[], None],
    local_workdir: Path,
    checkpoint_dir: Path,
    step: int,
    r2_delete_fn: Optional[Callable[[str], int]] = None,
) -> dict:
    """Driver hook fired at every full-checkpoint cadence (250M tokens
    by default).

    Sequence:
      1. save_fn() — train_v1's existing save_checkpoint call.
      2. If any candidate has pending_reval: run reval_orchestrator
         (handles the OOM-safe save/free/load/eval/restore protocol).
      3. Enqueue checkpoint dir to background uploader at
         FULL_CHECKPOINT priority.
      4. Persist updated pool snapshot to coordinator state.
    """
    summary = {"reval_summary": None, "uploader_enqueue": False}

    has_pending = any(c.pending_reval for c in ctx.pool.alive())
    if has_pending and ctx.current_king_hash:
        log.info("full-checkpoint cadence: %d candidate(s) pending re-eval",
                 sum(1 for c in ctx.pool.alive() if c.pending_reval))
        rs = run_reval_at_checkpoint(
            ctx.pool,
            current_king_hash=ctx.current_king_hash,
            save_fn=save_fn,
            free_training_state_fn=free_training_state_fn,
            load_king_fn=load_king_fn,
            free_king_fn=free_king_fn,
            download_candidate_fn=download_candidate_fn,
            load_candidate_fn=load_candidate_fn,
            free_candidate_fn=free_candidate_fn,
            eval_pair_fn=eval_pair_fn,
            restore_training_state_fn=restore_training_state_fn,
            local_workdir=local_workdir,
            r2_delete_fn=r2_delete_fn,
        )
        summary["reval_summary"] = rs
        ctx.recent_events.append(EventEntry(
            ts=_now_iso_short(),
            description=(f"full checkpoint @ {ctx.tokens_consumed/1e9:.1f}B; "
                         f"re-evaluated {rs.candidates_evaluated} candidate"
                         f"({rs.candidates_killed} killed)"),
        ))
    else:
        # Bare full-checkpoint without candidate re-eval (no pending).
        save_fn()

    # Enqueue to background uploader (best-effort).
    enqueued = ctx.uploader.enqueue_dir(
        checkpoint_dir,
        f"checkpoints/{ctx.run_name}/step-{step:07d}/",
        UploadPriority.FULL_CHECKPOINT,
    )
    summary["uploader_enqueue"] = enqueued

    # Persist pool changes.
    ctx.coordinator.set_candidate_pool_snapshot(ctx.pool.serialize())
    return summary


# ---------------------------------------------------------------------------
# Cadence: eval gate
# ---------------------------------------------------------------------------

def handle_eval_cadence(
    ctx: RunContext,
    *,
    artifact_path: Path,
    lcb: float,
    mu_hat: float,
    on_complete_upload: Optional[Callable[[bool, Any], None]] = None,
) -> str:
    """Driver hook at submission_every_tokens cadence after eval ran.

    Returns one of:
      "below_threshold"      eval did not qualify; nothing to do
      "stockpiled"           candidate added; no HOTKEY_READY signal,
                              dispatches EVAL_PASSED-equivalent
                              (EVAL_STOCKPILED) and stays in TRAINING
      "submission_pending"   candidate added AND HOTKEY_READY exists;
                              dispatches EVAL_PASSED and transitions to
                              SUBMISSION_PENDING

    Train_v1 must have already dispatched EVAL_TRIGGER_FIRED + EVAL_STARTED
    before calling this (i.e. coordinator is in EVAL_RUNNING). Driver
    completes the eval round-trip with the right event.
    """
    if ctx.coordinator.state != State.EVAL_RUNNING:
        raise RuntimeError(
            f"handle_eval_cadence requires EVAL_RUNNING; got "
            f"{ctx.coordinator.state.value!r}"
        )

    if mu_hat < ctx.candidate_threshold or lcb < ctx.candidate_threshold:
        ctx.coordinator.dispatch(Event.EVAL_FAILED,
                                 lcb=lcb, mu_hat=mu_hat,
                                 reason="below_threshold")
        return "below_threshold"

    # Add to pool.
    candidate, evicted = ctx.pool.add(
        artifact_path=str(artifact_path),
        tokens_consumed_at_eval=ctx.tokens_consumed,
        king_hash=ctx.current_king_hash or "<unknown>",
        lcb=lcb,
        mu_hat=mu_hat,
        r2_delete_fn=lambda key: 0,
    )
    ctx.recent_events.append(EventEntry(
        ts=_now_iso_short(),
        description=(f"New candidate {candidate.id} "
                     f"(LCB={lcb:.4f} vs current king)"),
    ))

    # Enqueue artifact upload at SUBMISSION priority.
    ctx.uploader.enqueue_dir(
        artifact_path,
        f"candidates/{ctx.run_name}/{candidate.id}/",
        UploadPriority.SUBMISSION,
        on_complete=on_complete_upload,
    )

    # Signal-presence decides EVAL_PASSED vs EVAL_STOCKPILED.
    sig_path = ctx.signal_dir / HOTKEY_READY_SIGNAL
    has_signal = sig_path.exists()
    if has_signal:
        ctx.coordinator.dispatch(Event.EVAL_PASSED,
                                 candidate_id=candidate.id,
                                 lcb=lcb, mu_hat=mu_hat)
        ctx.coordinator.set_candidate_pool_snapshot(ctx.pool.serialize())
        return "submission_pending"
    ctx.coordinator.dispatch(Event.EVAL_STOCKPILED,
                             candidate_id=candidate.id,
                             lcb=lcb, mu_hat=mu_hat,
                             reason="no_hotkey_ready_signal")
    ctx.coordinator.set_candidate_pool_snapshot(ctx.pool.serialize())
    return "stockpiled"


# ---------------------------------------------------------------------------
# SUBMISSION_PENDING handling
# ---------------------------------------------------------------------------

def handle_submission_pending(
    ctx: RunContext,
    *,
    read_seen_fn: Callable[[], Optional[set[str]]],
    submit_fn: Callable[[str, str, str, Any], dict],
    sanitize_fn: Optional[Callable[[Path], None]] = None,
    candidate_artifact_to_local_fn: Optional[Callable[[Any], Optional[Path]]] = None,
    wallet_resolver: Optional[Callable[[str, str], Optional[str]]] = None,
    poll_for_first_submit_gate: bool = True,
    first_submit_sleep_fn: Optional[Callable[[float], None]] = None,
) -> dict:
    """Driver hook called when coordinator is in SUBMISSION_PENDING.

    Sequence:
      1. check_first_submit_gate (only blocks once per run, latched
         via coordinator.first_submit_gate_passed).
      2. consume_hotkey_ready_signal (parses signal, picks candidate,
         resolves wallet, runs run_submit_flow on success).
      3. Returns result dict for telemetry.

    submit_fn signature: (wallet_name, hotkey_name, resolved_ss58,
    candidate) -> {"success": bool, ...}. wallet_name is required so
    production submit_fn can call derive_coldkey_prefix() (from
    submit_trained.py) to build the HF repo path that satisfies the
    validator's coldkey-prefix gate (validator.py:1875).

    On REJECTED first-submit gate: return early; coordinator is in
    TERMINAL_ERROR.
    On REJECTED hotkey_ready (e.g., burned hotkey): keep signal, return
    so caller can resume training (coordinator stays in SUBMISSION_PENDING
    if no submit attempted; transitions back to TRAINING via SUBMIT_REJECTED
    if submit ran and validator rejected).
    """
    out: dict = {"first_submit_gate": None, "hotkey_ready": None}

    if ctx.coordinator.state != State.SUBMISSION_PENDING:
        raise RuntimeError(
            f"handle_submission_pending requires SUBMISSION_PENDING; got "
            f"{ctx.coordinator.state.value!r}"
        )

    sleep_fn = first_submit_sleep_fn or time.sleep
    gate = check_first_submit_gate(
        ctx.coordinator,
        signal_dir=ctx.signal_dir if poll_for_first_submit_gate else None,
        sleep_fn=sleep_fn,
    )
    out["first_submit_gate"] = gate.outcome.value
    if gate.outcome == FirstSubmitGateOutcome.REJECTED:
        log.error("first-submit gate rejected; entering TERMINAL_ERROR")
        return out

    hr_kwargs: dict = dict(
        pool=ctx.pool,
        signal_dir=ctx.signal_dir,
        read_seen_fn=read_seen_fn,
        submit_fn=submit_fn,
        sanitize_fn=sanitize_fn,
        candidate_artifact_to_local_fn=candidate_artifact_to_local_fn,
    )
    if wallet_resolver is not None:
        hr_kwargs["wallet_resolver"] = wallet_resolver
    hr = consume_hotkey_ready_signal(ctx.coordinator, **hr_kwargs)
    out["hotkey_ready"] = hr.outcome.value
    out["selected_candidate_id"] = hr.selected_candidate_id

    if hr.outcome == HotkeyReadyOutcome.SUBMITTED:
        ctx.recent_events.append(EventEntry(
            ts=_now_iso_short(),
            description=(f"submitted candidate {hr.selected_candidate_id} "
                         f"as {hr.parsed_wallet}:{hr.parsed_hotkey_name}"),
        ))
    ctx.coordinator.set_candidate_pool_snapshot(ctx.pool.serialize())
    return out


# ---------------------------------------------------------------------------
# Periodic operator-facing updates
# ---------------------------------------------------------------------------

def update_morning_review(ctx: RunContext) -> Path:
    """Atomically write MORNING_REVIEW.md."""
    status = RunStatus(
        name=ctx.run_name,
        generated_at=_now_iso_short(),
        tokens_consumed=ctx.tokens_consumed,
        total_tokens=ctx.total_tokens,
        current_king_repo=ctx.current_king_repo or "<unknown>",
        current_king_nll=ctx.current_king_nll,
        current_king_accepted_at=ctx.current_king_accepted_at or "<unknown>",
    )
    text = render_morning_review(status, ctx.pool.candidates,
                                 events=ctx.recent_events[-20:],
                                 signal_dir=str(ctx.signal_dir))
    target = ctx.run_dir / MORNING_REVIEW_FILE
    tmp = target.with_suffix(".tmp")
    tmp.write_text(text)
    os.replace(tmp, target)
    return target


def write_heartbeat(ctx: RunContext) -> Path:
    """Atomic heartbeat write. Captures coordinator state, queue depth,
    pool counts. Used by external monitoring."""
    import json
    payload = {
        "ts": _now_iso_short(),
        "tokens_consumed": ctx.tokens_consumed,
        "coordinator_state": ctx.coordinator.state.value,
        "candidate_pool": {
            "alive": len(ctx.pool.alive()),
            "submitted": len(ctx.pool.submitted()),
            "dead": len(ctx.pool.dead()),
            "pending_reval": sum(1 for c in ctx.pool.alive()
                                 if c.pending_reval),
        },
        "uploader_telemetry": {
            "pending": ctx.uploader.pending_count(),
            "telemetry": ctx.uploader.telemetry().__dict__,
        },
        "current_king": {
            "repo": ctx.current_king_repo,
            "hash": ctx.current_king_hash,
        },
    }
    target = ctx.run_dir / HEARTBEAT_FILE
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str))
    os.replace(tmp, target)
    return target


# ---------------------------------------------------------------------------
# Shutdown
# ---------------------------------------------------------------------------

def shutdown(ctx: RunContext, *, timeout_s: float = 300.0) -> None:
    """Coordinated shutdown:
      1. Coordinator -> STOPPING (if not already there)
      2. Stop watchers
      3. Stop uploader (drains SUBMISSION items, hard-cutoff at timeout)
      4. Coordinator -> STOPPED
    """
    if ctx.coordinator.state not in (State.STOPPING, State.STOPPED,
                                     State.TERMINAL_ERROR):
        try:
            ctx.coordinator.dispatch(Event.SHUTDOWN_REQUESTED)
        except Exception as e:
            log.warning("dispatch SHUTDOWN_REQUESTED raised %s; continuing", e)

    if ctx.watcher_manager is not None:
        try:
            ctx.watcher_manager.shutdown()
        except Exception as e:
            log.warning("watcher shutdown raised %s; continuing", e)

    try:
        ctx.uploader.stop(timeout_s=timeout_s)
    except Exception as e:
        log.warning("uploader stop raised %s; continuing", e)

    if ctx.coordinator.state == State.STOPPING:
        try:
            ctx.coordinator.dispatch(Event.SHUTDOWN_COMPLETE)
        except Exception as e:
            log.warning("dispatch SHUTDOWN_COMPLETE raised %s; continuing", e)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso_short() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def install_request_stop_handler(ctx: RunContext) -> None:
    """SIGTERM/SIGINT handler that touches signals/REQUEST_STOP. The
    training loop polls ctx.stop_requested and exits gracefully."""
    sig_path = ctx.signal_dir / REQUEST_STOP_SIGNAL

    def _handler(signum, frame):
        log.warning("received signal %d; touching %s for graceful shutdown",
                    signum, sig_path)
        try:
            sig_path.write_text(f"signal_{signum}")
        except Exception as e:
            log.warning("REQUEST_STOP write failed: %s", e)

    try:
        _signal.signal(_signal.SIGTERM, _handler)
        _signal.signal(_signal.SIGINT, _handler)
    except (ValueError, OSError) as e:
        # ValueError: not in main thread. Acceptable — driver-level
        # handler is best-effort.
        log.info("signal handler install skipped: %s", e)
