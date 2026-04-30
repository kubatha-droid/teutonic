"""Integration tests: bridge wiring (Step 16-bridge).

Covers:
  - WatcherManager.on_dispatch_callback fires after coordinator.dispatch
  - The callback runs alongside (not gated on) FSM dispatch and only on
    successful dispatch (illegal transitions skip the hook)
  - R2Uploader.delete_prefix and download_file behave per spec
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

_TEUTONIC = Path(__file__).resolve().parent.parent
if str(_TEUTONIC) not in sys.path:
    sys.path.insert(0, str(_TEUTONIC))

from coordinator import Coordinator, Event, State
from r2_uploader import R2Uploader
from watchers import WatcherEvent, WatcherManager


# ---------------------------------------------------------------------------
# Watcher dispatch hook
# ---------------------------------------------------------------------------

class _FakeWatcher:
    def __init__(self, name="king", events=None):
        self.name = name
        self._events = list(events or [])
        self._alive = True
        self._hb = 0.0
    def start(self): pass
    def stop(self, timeout=None): self._alive = False
    def is_alive(self): return self._alive
    def poll_events(self):
        out, self._events = self._events, []
        return out
    def last_heartbeat(self): return self._hb


def test_watcher_dispatch_callback_fires_after_successful_dispatch():
    """The bridge hook must run only after coordinator.dispatch succeeds."""
    c = Coordinator()
    c.dispatch(Event.INITIALIZED)  # IDLE -> TRAINING

    callback_calls = []
    w = _FakeWatcher(events=[
        WatcherEvent(event_type="new_king_detected",
                     payload={"king_hash": "abc123"}),
    ])
    mgr = WatcherManager(
        coordinator=c, watchers=[w],
        on_dispatch_callback=lambda ev: callback_calls.append(ev),
    )
    mgr.tick()

    assert len(callback_calls) == 1
    assert callback_calls[0].event_type == "new_king_detected"
    assert callback_calls[0].payload["king_hash"] == "abc123"
    # FSM transitioned correctly too.
    assert c.state == State.SWAP_DECISION


def test_watcher_dispatch_callback_skipped_on_illegal_transition():
    """If coordinator rejects the dispatch (illegal transition), the
    bridge hook does NOT fire — no side effect from a rejected event."""
    c = Coordinator()
    c.dispatch(Event.INITIALIZED)
    c.dispatch(Event.SHUTDOWN_REQUESTED)
    assert c.state == State.STOPPING
    # NEW_KING_DETECTED is illegal from STOPPING.

    callback_calls = []
    w = _FakeWatcher(events=[
        WatcherEvent(event_type="new_king_detected",
                     payload={"king_hash": "x"}),
    ])
    mgr = WatcherManager(
        coordinator=c, watchers=[w],
        on_dispatch_callback=lambda ev: callback_calls.append(ev),
    )
    mgr.tick()
    assert callback_calls == []  # not invoked


def test_watcher_dispatch_callback_exception_does_not_propagate():
    """Hook exceptions are best-effort — caught, logged, training
    continues."""
    c = Coordinator()
    c.dispatch(Event.INITIALIZED)

    def _broken_hook(ev):
        raise RuntimeError("hook bug")

    w = _FakeWatcher(events=[
        WatcherEvent(event_type="new_king_detected", payload={}),
    ])
    mgr = WatcherManager(
        coordinator=c, watchers=[w],
        on_dispatch_callback=_broken_hook,
    )
    # Must not raise.
    mgr.tick()
    assert c.state == State.SWAP_DECISION


def test_watcher_dispatch_callback_default_none_is_noop():
    """Default callback=None means no side effect runs (backwards compat
    with existing watcher tests)."""
    c = Coordinator()
    c.dispatch(Event.INITIALIZED)
    w = _FakeWatcher(events=[
        WatcherEvent(event_type="new_king_detected", payload={}),
    ])
    mgr = WatcherManager(coordinator=c, watchers=[w])  # no callback
    mgr.tick()  # must not raise
    assert c.state == State.SWAP_DECISION


# ---------------------------------------------------------------------------
# R2Uploader.delete_prefix
# ---------------------------------------------------------------------------

def test_r2_delete_prefix_returns_zero_when_client_init_fails(monkeypatch):
    """No creds -> client returns None -> delete_prefix returns 0,
    never raises."""
    u = R2Uploader(bucket="t", endpoint="https://x")
    # Force client init failure.
    u._client_init_failed = True
    assert u.delete_prefix("candidates/run-001/dead/") == 0


def test_r2_delete_prefix_paginates_and_batches(monkeypatch):
    """Deletes all matching objects via the boto3 paginator + delete_objects.
    1500 objects -> two batches of 1000+500."""
    fake_client = MagicMock()
    objects_page1 = [{"Key": f"prefix/obj_{i}"} for i in range(1000)]
    objects_page2 = [{"Key": f"prefix/obj_{i}"} for i in range(1000, 1500)]
    fake_client.get_paginator.return_value.paginate.return_value = [
        {"Contents": objects_page1},
        {"Contents": objects_page2},
    ]
    u = R2Uploader(bucket="t", endpoint="https://x")
    u._client = fake_client

    deleted = u.delete_prefix("prefix/")
    assert deleted == 1500
    # Two delete_objects calls.
    assert fake_client.delete_objects.call_count == 2


def test_r2_delete_prefix_empty_prefix_returns_zero(monkeypatch):
    fake_client = MagicMock()
    fake_client.get_paginator.return_value.paginate.return_value = [
        {"Contents": []},
    ]
    u = R2Uploader(bucket="t", endpoint="https://x")
    u._client = fake_client
    assert u.delete_prefix("nothing/") == 0
    fake_client.delete_objects.assert_not_called()


def test_r2_delete_prefix_swallows_exceptions(monkeypatch):
    fake_client = MagicMock()
    fake_client.get_paginator.side_effect = RuntimeError("boom")
    u = R2Uploader(bucket="t", endpoint="https://x")
    u._client = fake_client
    assert u.delete_prefix("anything/") == 0


# ---------------------------------------------------------------------------
# R2Uploader.download_file
# ---------------------------------------------------------------------------

def test_r2_download_file_creates_parent_dirs_and_returns_true(tmp_path):
    fake_client = MagicMock()
    target = tmp_path / "deep" / "nested" / "out.safetensors"

    def _download_file(bucket, key, local):
        Path(local).write_text("ok")

    fake_client.download_file.side_effect = _download_file
    u = R2Uploader(bucket="t", endpoint="https://x")
    u._client = fake_client

    ok = u.download_file("candidates/run-001/cand/state.pt", target)
    assert ok is True
    assert target.exists()
    fake_client.download_file.assert_called_once()


def test_r2_download_file_returns_false_on_failure(tmp_path):
    fake_client = MagicMock()
    fake_client.download_file.side_effect = RuntimeError("boom")
    u = R2Uploader(bucket="t", endpoint="https://x")
    u._client = fake_client
    target = tmp_path / "out.bin"
    assert u.download_file("nope/key", target) is False


def test_r2_download_file_returns_false_when_client_unavailable(tmp_path):
    u = R2Uploader(bucket="t", endpoint="https://x")
    u._client_init_failed = True
    target = tmp_path / "out.bin"
    assert u.download_file("any/key", target) is False
