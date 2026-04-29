"""Tests for the unsigned-fallback in eval_torch.R2.

1. test_unsigned_client_reaches_public_bucket — real network HEAD on Hippius
   using access_key="dummy". Asserts the unsigned client actually works.
2. test_authed_client_still_constructs — non-dummy creds still build a
   boto3 client without raising (no network).
3. test_unsigned_ds_client — DS branch with ds_access="dummy" builds with
   UNSIGNED.
"""
from __future__ import annotations

import importlib
import os
import sys

import botocore
import pytest

if "/root/teutonic" not in sys.path:
    sys.path.insert(0, "/root/teutonic")


R2_ENV_VARS = (
    "TEUTONIC_R2_ENDPOINT", "TEUTONIC_R2_BUCKET",
    "TEUTONIC_R2_ACCESS_KEY", "TEUTONIC_R2_SECRET_KEY",
    "TEUTONIC_DS_ENDPOINT", "TEUTONIC_DS_BUCKET",
    "TEUTONIC_DS_ACCESS_KEY", "TEUTONIC_DS_SECRET_KEY",
)


@pytest.fixture
def env_sandbox():
    """Snapshot + restore all TEUTONIC_R2_/DS_ env vars around each test."""
    saved = {k: os.environ.get(k) for k in R2_ENV_VARS}
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _reload_eval_torch():
    """Force a fresh import so env vars are picked up on R2() construction.
    R2 reads env on every __init__, so reload isn't strictly required, but
    we keep it to guarantee no module-level caching surprises."""
    import eval_torch
    importlib.reload(eval_torch)
    return eval_torch


def test_unsigned_client_reaches_public_bucket(env_sandbox):
    """Real HEAD against Hippius public bucket using dummy creds. This is
    the ground truth — if this passes, the overnight probes will work."""
    os.environ["TEUTONIC_R2_ENDPOINT"] = "https://s3.hippius.com"
    os.environ["TEUTONIC_R2_BUCKET"] = "teutonic-sn3"
    os.environ["TEUTONIC_R2_ACCESS_KEY"] = "dummy"
    os.environ["TEUTONIC_R2_SECRET_KEY"] = "dummy"
    for k in ("TEUTONIC_DS_ENDPOINT", "TEUTONIC_DS_ACCESS_KEY",
              "TEUTONIC_DS_SECRET_KEY", "TEUTONIC_DS_BUCKET"):
        os.environ.pop(k, None)

    et = _reload_eval_torch()
    r2 = et.R2()
    # Sanity: client was built with UNSIGNED signature
    assert r2.client.meta.config.signature_version is botocore.UNSIGNED, \
        f"unsigned path not taken; signature_version={r2.client.meta.config.signature_version!r}"

    # Real HEAD against the authoritative bucket layout (v2).
    resp = r2.client.head_object(
        Bucket="teutonic-sn3", Key="dataset/v2/manifest.json")
    assert resp["ContentLength"] > 0, f"empty manifest: {resp}"
    # Secondary: a real shard must also be headable.
    resp2 = r2.client.head_object(
        Bucket="teutonic-sn3", Key="dataset/v2/shards/shard_000000.npy")
    assert resp2["ContentLength"] > 0


def test_authed_client_still_constructs(env_sandbox):
    """With a non-dummy access key the existing auth'd path runs. We only
    verify construction (no network call) — the auth'd code is unchanged
    from pre-patch, so any breakage here = the patch's else branch is wrong."""
    os.environ["TEUTONIC_R2_ENDPOINT"] = "https://example.invalid"
    os.environ["TEUTONIC_R2_BUCKET"] = "some-bucket"
    os.environ["TEUTONIC_R2_ACCESS_KEY"] = "AKIAreal"
    os.environ["TEUTONIC_R2_SECRET_KEY"] = "real-secret"
    for k in ("TEUTONIC_DS_ENDPOINT", "TEUTONIC_DS_ACCESS_KEY",
              "TEUTONIC_DS_SECRET_KEY", "TEUTONIC_DS_BUCKET"):
        os.environ.pop(k, None)

    et = _reload_eval_torch()
    r2 = et.R2()
    assert r2.client is not None
    # Must not have hit the unsigned branch
    assert r2.client.meta.config.signature_version is not botocore.UNSIGNED
    # ds_client falls back to client when DS_* unset
    assert r2.ds_client is r2.client


def test_unsigned_ds_client(env_sandbox):
    """DS branch with ds_access='dummy' builds with UNSIGNED."""
    os.environ["TEUTONIC_R2_ENDPOINT"] = "https://example.invalid"
    os.environ["TEUTONIC_R2_BUCKET"] = "primary"
    os.environ["TEUTONIC_R2_ACCESS_KEY"] = "AKIAreal"
    os.environ["TEUTONIC_R2_SECRET_KEY"] = "real-secret"
    os.environ["TEUTONIC_DS_ENDPOINT"] = "https://s3.hippius.com"
    os.environ["TEUTONIC_DS_BUCKET"] = "teutonic-sn3"
    os.environ["TEUTONIC_DS_ACCESS_KEY"] = "dummy"
    os.environ["TEUTONIC_DS_SECRET_KEY"] = "dummy"

    et = _reload_eval_torch()
    r2 = et.R2()
    assert r2.ds_client is not r2.client  # separate client built
    assert r2.ds_client.meta.config.signature_version is botocore.UNSIGNED
    # primary auth'd client path still works
    assert r2.client.meta.config.signature_version is not botocore.UNSIGNED
