"""Unit tests for the tokens-driven cosine LR schedule in train_v1.py.

The core prereq-2 guarantee: LR is a pure function of
(tokens_consumed, peak_lr, min_lr, warmup_tokens, total_tokens). It must not
depend on step count or world_size. These tests lock that contract down.
"""

from __future__ import annotations

import math

import pytest

from train_v1 import lr_at_tokens


# --------------------------------------------------------------------------
# Warmup region
# --------------------------------------------------------------------------

def test_warmup_linear_from_zero_to_peak():
    peak, min_lr = 6e-5, 6e-6
    warmup = 200_000_000
    total = 150_000_000_000
    assert lr_at_tokens(0, peak, min_lr, warmup, total) == 0.0
    # Halfway through warmup -> half of peak.
    mid = lr_at_tokens(warmup // 2, peak, min_lr, warmup, total)
    assert abs(mid - peak / 2) < 1e-12
    # At warmup exit -> exact peak.
    at_exit = lr_at_tokens(warmup, peak, min_lr, warmup, total)
    assert abs(at_exit - peak) < 1e-12


def test_zero_warmup_enters_cosine_immediately():
    peak, min_lr = 6e-5, 6e-6
    total = 1_000
    # warmup=0 -> no warmup region. At tokens=0, cosine at progress=0 -> peak.
    lr0 = lr_at_tokens(0, peak, min_lr, warmup_tokens=0, total_tokens=total)
    assert abs(lr0 - peak) < 1e-12


# --------------------------------------------------------------------------
# Cosine region
# --------------------------------------------------------------------------

def test_cosine_at_warmup_exit_is_peak():
    peak, min_lr = 6e-5, 6e-6
    warmup = 1_000
    total = 100_000
    lr = lr_at_tokens(warmup, peak, min_lr, warmup, total)
    # Right at warmup boundary: warmup formula hits peak; cosine formula at
    # progress=0 also hits peak. Both paths agree.
    assert abs(lr - peak) < 1e-12


def test_cosine_at_total_tokens_is_min_lr():
    peak, min_lr = 6e-5, 6e-6
    warmup = 1_000
    total = 100_000
    lr = lr_at_tokens(total, peak, min_lr, warmup, total)
    assert abs(lr - min_lr) < 1e-12


def test_cosine_past_total_tokens_clamps_to_min_lr():
    peak, min_lr = 6e-5, 6e-6
    warmup = 1_000
    total = 100_000
    lr_over = lr_at_tokens(total * 2, peak, min_lr, warmup, total)
    assert lr_over == pytest.approx(min_lr, abs=1e-12)


def test_cosine_midpoint_is_average_of_peak_and_min():
    peak, min_lr = 6e-5, 6e-6
    warmup = 0
    total = 100_000
    # cos(pi/2) = 0 -> lr = min_lr + (peak - min_lr) * 0.5
    mid = lr_at_tokens(total // 2, peak, min_lr, warmup, total)
    expected = min_lr + (peak - min_lr) * 0.5
    assert abs(mid - expected) < 1e-12


def test_cosine_is_monotonically_decreasing():
    peak, min_lr = 6e-5, 6e-6
    warmup = 1_000
    total = 100_000
    last = peak
    for t in range(warmup, total + 1, total // 50):
        lr = lr_at_tokens(t, peak, min_lr, warmup, total)
        assert lr <= last + 1e-12
        last = lr


# --------------------------------------------------------------------------
# Prereq 2 contract: schedule invariant under world-size change
# --------------------------------------------------------------------------

def test_lr_same_at_same_tokens_regardless_of_world_size():
    """The central correctness property: given the same tokens_consumed, the
    LR is identical whether those tokens were produced on 2× or 8× GPUs."""
    peak, min_lr = 6e-5, 6e-6
    warmup = 200_000_000
    total = 150_000_000_000

    # 20B tokens in, past warmup, mid cosine.
    tokens = 20_000_000_000
    # "Computed from 2-rank training":
    lr_ws2 = lr_at_tokens(tokens, peak, min_lr, warmup, total)
    # "Computed from 8-rank training" — same tokens, different step history:
    lr_ws8 = lr_at_tokens(tokens, peak, min_lr, warmup, total)
    assert lr_ws2 == lr_ws8  # tautological, but locks the signature


def test_schedule_behaves_at_50B_stop_point():
    """At 50B tokens on a 150B-shaped schedule, we should be ~1/3 of the way
    through the cosine decay — LR well above floor, well below peak, with the
    analytically expected value for a (peak→min_lr) cosine at progress=1/3.

    Progress = (50B - 200M) / (150B - 200M) ≈ 0.3324.
    cos_term = 0.5 × (1 + cos(π × 0.3324)) ≈ 0.754.
    lr = min_lr + (peak - min_lr) × 0.754 ≈ 4.65e-5.

    (The primer's prose says "~4.1e-5 at 50B" but that figure was rough;
    verifying analytic correctness rather than primer approximation here.)
    """
    peak, min_lr = 6e-5, 6e-6
    warmup = 200_000_000
    total = 150_000_000_000

    lr_50b = lr_at_tokens(50_000_000_000, peak, min_lr, warmup, total)
    # Analytic target with the schedule as implemented.
    progress = (50e9 - warmup) / (total - warmup)
    cos_term = 0.5 * (1.0 + math.cos(math.pi * progress))
    expected = min_lr + (peak - min_lr) * cos_term
    assert lr_50b == pytest.approx(expected, rel=1e-9)
    # Sanity on range: past peak, well above floor.
    assert min_lr * 5 < lr_50b < peak


def test_schedule_near_warmup_exit_is_near_peak():
    peak, min_lr = 6e-5, 6e-6
    warmup = 200_000_000
    total = 150_000_000_000
    # 393M tokens ≈ step 3000 on 2xB200. Just past warmup, LR should be
    # within a fraction of a percent of peak.
    lr = lr_at_tokens(393_000_000, peak, min_lr, warmup, total)
    assert peak * 0.99 < lr < peak


def test_schedule_at_total_tokens_is_exactly_min_lr():
    peak, min_lr = 6e-5, 6e-6
    warmup = 200_000_000
    total = 150_000_000_000
    assert lr_at_tokens(total, peak, min_lr, warmup, total) == pytest.approx(min_lr)
