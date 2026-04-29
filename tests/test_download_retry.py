"""Tests for the _download_range_with_retry wrapper in eval_torch.

Regression guard for the Hippius streaming failure seen at 2026-04-24 00:02 UTC
(IncompleteRead 4 MB into a 130 MB chunk; aborted the whole sweep).
"""
from __future__ import annotations

import http.client
import sys

import botocore.exceptions
import pytest

if "/root/teutonic" not in sys.path:
    sys.path.insert(0, "/root/teutonic")

import eval_torch


class _StubClient:
    """Minimal ds_client stub. `fail_times` controls how many initial
    get_object calls raise before one finally returns a stub Body."""

    def __init__(self, fail_times: int, exc_factory):
        self.call_count = 0
        self._fail_times = fail_times
        self._exc_factory = exc_factory

    def get_object(self, **kwargs):
        self.call_count += 1
        if self.call_count <= self._fail_times:
            raise self._exc_factory()

        class _Body:
            def read(self_inner):
                return b"payload-bytes"

        return {"Body": _Body()}


@pytest.fixture(autouse=True)
def fast_sleep(monkeypatch):
    """Collapse time.sleep so tests run in ms, not minutes."""
    monkeypatch.setattr(eval_torch.time, "sleep", lambda _s: None)


def _rse():
    return botocore.exceptions.ResponseStreamingError(
        error=RuntimeError("simulated Hippius flake"))


def test_succeeds_on_third_attempt():
    """Two ResponseStreamingError failures, then success on attempt 3.
    Matches the exact exception seen in production."""
    stub = _StubClient(fail_times=2, exc_factory=_rse)
    out = eval_torch._download_range_with_retry(stub, "b", "k", 0, 100)
    assert out == b"payload-bytes"
    assert stub.call_count == 3


def test_succeeds_on_incomplete_read():
    """IncompleteRead (raw http.client exception, in case botocore lets it
    through unwrapped) is also treated as transient."""
    def exc():
        return http.client.IncompleteRead(partial=b"xx", expected=100)

    stub = _StubClient(fail_times=1, exc_factory=exc)
    out = eval_torch._download_range_with_retry(stub, "b", "k", 0, 100)
    assert out == b"payload-bytes"
    assert stub.call_count == 2


def test_succeeds_on_connection_error():
    stub = _StubClient(fail_times=1,
                       exc_factory=lambda: ConnectionError("tcp reset"))
    out = eval_torch._download_range_with_retry(stub, "b", "k", 0, 100)
    assert out == b"payload-bytes"
    assert stub.call_count == 2


def test_fails_after_all_retries_exhausted():
    """All attempts (initial + 3 retries = 4 total) fail → original exc raised."""
    stub = _StubClient(fail_times=10, exc_factory=_rse)
    with pytest.raises(botocore.exceptions.ResponseStreamingError):
        eval_torch._download_range_with_retry(stub, "b", "k", 0, 100)
    assert stub.call_count == 4  # 1 initial + 3 retries


def test_non_transient_exception_not_retried():
    """A 403 / auth error is NOT transient → raise immediately."""
    def exc():
        return botocore.exceptions.ClientError(
            error_response={"Error": {"Code": "403", "Message": "Forbidden"}},
            operation_name="GetObject")

    stub = _StubClient(fail_times=10, exc_factory=exc)
    with pytest.raises(botocore.exceptions.ClientError):
        eval_torch._download_range_with_retry(stub, "b", "k", 0, 100)
    assert stub.call_count == 1  # no retries — ClientError not in our catch list
