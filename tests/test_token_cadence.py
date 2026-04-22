"""Tests for token-based vs step-based save cadence (Task 2).

Exercises the pure decision function `train_v1.cadence_fires` across the
cases that matter:
- token-cadence crossing a bucket boundary during a single optimizer step
  fires exactly once
- in-bucket consecutive steps don't fire
- token-cadence wins when both are configured
- step-cadence fallback when token-cadence is 0
- world-size invariance: same tokens_consumed progression on ws=2 and
  ws=8 fires at the same token points (not step points)
"""
from __future__ import annotations

import pytest

from train_v1 import cadence_fires


# --------------------------------------------------------------------------
# Token cadence: bucket crossing
# --------------------------------------------------------------------------

def test_token_cadence_fires_on_first_crossing():
    """2B cadence: 1.95B → 2.05B crosses the 2B boundary → fire."""
    cadence = 2_000_000_000
    assert cadence_fires(
        tokens_consumed=2_050_000_000,
        prev_tokens_consumed=1_950_000_000,
        tokens_cadence=cadence,
        step=100, step_cadence=99999,  # step-cadence must be inert
    )


def test_token_cadence_does_not_fire_within_bucket():
    """2B cadence: 2.1B → 2.2B both in bucket 1 → no fire."""
    cadence = 2_000_000_000
    assert not cadence_fires(
        tokens_consumed=2_200_000_000,
        prev_tokens_consumed=2_100_000_000,
        tokens_cadence=cadence,
        step=100, step_cadence=99999,
    )


def test_token_cadence_fires_at_exact_boundary():
    """Step that lands tokens_consumed exactly on cadence boundary
    (prev < cadence, cur == cadence) → fires."""
    cadence = 2_000_000_000
    assert cadence_fires(
        tokens_consumed=2_000_000_000,
        prev_tokens_consumed=1_999_000_000,
        tokens_cadence=cadence,
        step=5, step_cadence=99999,
    )


def test_token_cadence_fires_on_every_bucket_boundary_over_long_run():
    """Simulate a run at ws=8 (step_tokens=524288), cadence=2B.
    Expect exactly one fire per 2B-token bucket, regardless of step count."""
    cadence = 2_000_000_000
    step_tokens = 524_288  # ws=8, mb=16, ga=2, seq_len=2048
    tokens = 0
    fires_at_tokens: list[int] = []
    step = 0
    while tokens < 10_000_000_000:
        prev = tokens
        tokens += step_tokens
        step += 1
        if cadence_fires(tokens, prev, cadence, step, step_cadence=99999):
            fires_at_tokens.append(tokens)
    # Over 0-10B there should be exactly 5 bucket crossings: at ~2B, ~4B,
    # ~6B, ~8B, ~10B. Each fire is the FIRST step after crossing.
    assert len(fires_at_tokens) == 5
    # Each fire should be within `step_tokens` of the nominal cadence multiple.
    for i, t in enumerate(fires_at_tokens, start=1):
        nominal = i * cadence
        assert nominal <= t < nominal + step_tokens, (
            f"fire {i} at tokens={t} not in [{nominal}, {nominal+step_tokens})"
        )


# --------------------------------------------------------------------------
# Step cadence (legacy) + fallback
# --------------------------------------------------------------------------

def test_step_cadence_used_when_token_cadence_is_zero():
    """tokens_cadence=0: fall back to step % step_cadence == 0."""
    assert cadence_fires(
        tokens_consumed=12345, prev_tokens_consumed=10000,
        tokens_cadence=0,
        step=3000, step_cadence=3000,  # 3000 % 3000 == 0 → fire
    )
    assert not cadence_fires(
        tokens_consumed=12345, prev_tokens_consumed=10000,
        tokens_cadence=0,
        step=2999, step_cadence=3000,  # 2999 % 3000 != 0 → no fire
    )


def test_token_cadence_overrides_step_cadence():
    """Both set: tokens wins. Step boundary alone does not fire."""
    # tokens in-bucket, but step on boundary.
    assert not cadence_fires(
        tokens_consumed=2_200_000_000,
        prev_tokens_consumed=2_100_000_000,
        tokens_cadence=2_000_000_000,
        step=3000, step_cadence=3000,  # step says yes, but tokens stay in bucket 1
    )
    # tokens cross bucket, step not boundary.
    assert cadence_fires(
        tokens_consumed=2_050_000_000,
        prev_tokens_consumed=1_950_000_000,
        tokens_cadence=2_000_000_000,
        step=2999, step_cadence=3000,  # step says no, but tokens cross → fire
    )


# --------------------------------------------------------------------------
# World-size invariance
# --------------------------------------------------------------------------

def test_token_cadence_world_size_invariant():
    """Same tokens_consumed sequence produces fires at the same token
    values whether the steps came from ws=2 or ws=8. The step number
    is different (4x fewer on ws=8), but the fire points in token-space
    are identical."""
    cadence = 1_000_000_000  # 1B for speed

    def simulate(step_tokens: int):
        tokens = 0
        step = 0
        fires: list[int] = []
        while tokens < 5_000_000_000:
            prev = tokens
            tokens += step_tokens
            step += 1
            if cadence_fires(tokens, prev, cadence, step, 99999):
                fires.append(tokens)
        return fires

    ws2 = simulate(step_tokens=131_072)   # ws=2
    ws8 = simulate(step_tokens=524_288)   # ws=8
    # Fire points differ slightly because each ws overshoots the bucket by
    # up to step_tokens on its first crossing. But the NUMBER of fires is
    # the same, and each is within step_tokens of the nominal bucket edge.
    assert len(ws2) == len(ws8) == 5
    for t2, t8, i in zip(ws2, ws8, range(1, 6)):
        nominal = i * cadence
        assert nominal <= t2 < nominal + 131_072, f"ws2 fire {i}: {t2} off"
        assert nominal <= t8 < nominal + 524_288, f"ws8 fire {i}: {t8} off"


# --------------------------------------------------------------------------
# Edge cases
# --------------------------------------------------------------------------

def test_token_cadence_does_not_fire_at_tokens_zero():
    """First step from tokens=0 to tokens=N with cadence>N: no fire
    (bucket 0 → bucket 0)."""
    assert not cadence_fires(
        tokens_consumed=500_000,
        prev_tokens_consumed=0,
        tokens_cadence=1_000_000,
        step=1, step_cadence=99999,
    )


def test_token_cadence_fires_exactly_once_per_bucket_even_on_large_step():
    """If a single step spans multiple buckets (shouldn't happen in
    practice but defensive), we still fire once — the bucket diff is >0,
    which is all that matters."""
    cadence = 1_000
    # prev bucket=0, cur bucket=5 → fires ONCE.
    assert cadence_fires(
        tokens_consumed=5_500,
        prev_tokens_consumed=500,
        tokens_cadence=cadence,
        step=1, step_cadence=99999,
    )


def test_resume_state_fires_at_next_natural_boundary():
    """After a resume at tokens_consumed=3.145B (like our main run state),
    with cadence=2B, the NEXT fire should be at the first step where
    tokens_consumed crosses 4B.

    Stateless: no ckpt state needed for cadence tracking — the bucket
    math reconstructs the correct phase from the saved tokens_consumed.
    """
    cadence = 2_000_000_000
    step_tokens = 524_288  # ws=8
    tokens = 3_145_728_000  # our real main-run state at step 24000
    step = 0
    fires: list[int] = []
    while tokens < 5_000_000_000:
        prev = tokens
        tokens += step_tokens
        step += 1
        if cadence_fires(tokens, prev, cadence, step, 99999):
            fires.append(tokens)
    # We started in bucket 1, should cross to bucket 2 at 4B, no further
    # crossings before hitting 5B (which is still in bucket 2).
    assert len(fires) == 1
    assert 4_000_000_000 <= fires[0] < 4_000_000_000 + step_tokens
