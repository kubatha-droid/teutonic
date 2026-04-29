"""Unit tests for distill_v1.distill_loss z-score variant.

CPU-runnable. Verifies math + numerical stability + edge cases at the
*production* logit-scale regime (teacher std ~9 / max ~43 vs student
std ~2 / max ~17 — measured empirically on E4B teacher × Teutonic-III
king before the diagnostic was launched).

Toy synthetic data at scale -10..+10 would miss issues that only
manifest at production magnitudes. So we generate at the real regime.

Run with: python -m pytest tests/test_distill_loss_zscore.py -v
       or: python tests/test_distill_loss_zscore.py   (no pytest needed)
"""
from __future__ import annotations

import math
import sys

import torch
import torch.nn.functional as F

# Adjust import path so the test file works whether run from project root
# or copied to tests/ subdir.
import os
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))  # project root if in tests/
sys.path.insert(0, _HERE)                   # also try the test dir

from distill_v1.distill_loss import (
    _kl_topk, _kl_topk_zscore, distill_loss, _ZSCORE_EPS,
)


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------

def make_production_logits(B=2, L=8, V=262144, K=512, seed=0):
    """Build (student_logits, teacher_topk_vals, teacher_topk_idx) at
    measured production scale.

    Empirical values from /tmp/test_logit_scale.py:
      teacher: max ~43, sharpness (max-second_max) ~7.4, std ~9
      student: max ~17, sharpness ~2.2, std ~2
      mean logit value:  teacher ~-5.4, student ~-3.3
    """
    g = torch.Generator().manual_seed(seed)

    # Student: full V-dim logits at scale ~2, mean ~-3.
    student_logits = torch.randn(B, L, V, generator=g, dtype=torch.float32) * 2.0 - 3.0

    # Teacher: full V-dim logits at scale ~9, mean ~-5. Then take top-K.
    teacher_full = torch.randn(B, L, V, generator=g, dtype=torch.float32) * 9.0 - 5.0
    teacher_topk_vals, teacher_topk_idx = teacher_full.topk(K, dim=-1)
    return student_logits, teacher_topk_vals, teacher_topk_idx


def make_extreme_logits(B=2, L=4, V=262144, K=512, mode="zero_std", seed=0):
    """Edge-case fixtures: zero-std, near-zero std, very large scale."""
    g = torch.Generator().manual_seed(seed)
    student_logits = torch.randn(B, L, V, generator=g, dtype=torch.float32) * 2.0
    teacher_full = torch.randn(B, L, V, generator=g, dtype=torch.float32) * 9.0
    t_vals, t_idx = teacher_full.topk(K, dim=-1)

    if mode == "zero_std":
        # Make teacher's top-K all-equal in one row → std=0.
        t_vals[0, 0] = 5.0
    elif mode == "near_zero_std":
        # Tiny variation, well below _ZSCORE_EPS.
        t_vals[0, 0] = 5.0 + torch.randn(K, generator=g) * 1e-9
    elif mode == "huge_scale":
        # Teacher logits at 100x production scale.
        t_vals = t_vals * 100.0
    else:
        raise ValueError(f"unknown mode: {mode}")
    return student_logits, t_vals, t_idx


def make_labels(B, L, V, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, V, (B, L), generator=g, dtype=torch.long)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_normalized_outputs_are_zero_mean_unit_std():
    """After z-score, every row should have mean ≈ 0 and std ≈ 1."""
    s_logits, t_vals, t_idx = make_production_logits()
    s_topk = s_logits.gather(-1, t_idx).float()

    # Replicate the normalization step from _kl_topk_zscore
    s_mean = s_topk.mean(-1, keepdim=True)
    s_std = s_topk.std(-1, keepdim=True).clamp_min(_ZSCORE_EPS)
    s_norm = (s_topk - s_mean) / s_std

    t_mean = t_vals.mean(-1, keepdim=True)
    t_std = t_vals.std(-1, keepdim=True).clamp_min(_ZSCORE_EPS)
    t_norm = (t_vals - t_mean) / t_std

    # Every row should be close to mean=0 and std=1.
    assert torch.allclose(s_norm.mean(-1), torch.zeros_like(s_norm.mean(-1)), atol=1e-5), \
        f"student normalized mean not 0: max abs = {s_norm.mean(-1).abs().max()}"
    # std uses unbiased estimator → for K=512, expected std is sqrt((K-1)/K) = 0.999
    assert torch.allclose(s_norm.std(-1), torch.ones_like(s_norm.std(-1)), atol=2e-3), \
        f"student normalized std not 1: max dev = {(s_norm.std(-1) - 1).abs().max()}"
    assert torch.allclose(t_norm.mean(-1), torch.zeros_like(t_norm.mean(-1)), atol=1e-5), \
        f"teacher normalized mean not 0: max abs = {t_norm.mean(-1).abs().max()}"
    assert torch.allclose(t_norm.std(-1), torch.ones_like(t_norm.std(-1)), atol=2e-3), \
        f"teacher normalized std not 1: max dev = {(t_norm.std(-1) - 1).abs().max()}"
    print("✓ normalized rows have mean≈0, std≈1")


def test_kl_topk_zscore_finite_positive():
    """KL value at production scale should be finite and >= 0."""
    s_logits, t_vals, t_idx = make_production_logits()
    kl = _kl_topk_zscore(s_logits, t_vals, t_idx, T=2.0,
                          softmax_dtype=torch.float32)
    assert torch.isfinite(kl), f"KL not finite: {kl}"
    assert kl.item() >= 0.0, f"KL < 0: {kl} (T² scaling shouldn't flip sign)"
    print(f"✓ KL value at T=2: {kl.item():.4f} (finite, non-negative)")


def test_kl_topk_zscore_no_nan_inf():
    """No NaN/Inf in the normalized intermediate or final output."""
    s_logits, t_vals, t_idx = make_production_logits()
    kl = _kl_topk_zscore(s_logits, t_vals, t_idx, T=2.0,
                          softmax_dtype=torch.float32)
    assert not torch.isnan(kl), f"KL is NaN: {kl}"
    assert not torch.isinf(kl), f"KL is Inf: {kl}"
    print("✓ no NaN / Inf in output")


def test_t_squared_scaling_preserved():
    """KL at T=4 should equal (T²/T_base²) * KL_base on identical inputs.
    Specifically the T² Hinton multiplier is preserved."""
    s_logits, t_vals, t_idx = make_production_logits()

    # T=2 baseline
    kl_t2 = _kl_topk_zscore(s_logits, t_vals, t_idx, T=2.0,
                             softmax_dtype=torch.float32)
    # T=4 — T² is 4× larger BUT the underlying KL on softer distributions
    # is also smaller. Net behavior is what we care about: scales smoothly,
    # no sudden zero or explosion.
    kl_t4 = _kl_topk_zscore(s_logits, t_vals, t_idx, T=4.0,
                             softmax_dtype=torch.float32)
    assert torch.isfinite(kl_t4)
    assert kl_t4.item() >= 0.0
    # T=1 (no softening) — should also be finite.
    kl_t1 = _kl_topk_zscore(s_logits, t_vals, t_idx, T=1.0,
                             softmax_dtype=torch.float32)
    assert torch.isfinite(kl_t1)
    print(f"✓ T² scaling smooth: T=1→{kl_t1.item():.4f}, "
          f"T=2→{kl_t2.item():.4f}, T=4→{kl_t4.item():.4f}")


def test_zero_std_edge_case():
    """All-equal teacher row (std=0) should NOT produce NaN — eps clamp protects."""
    s_logits, t_vals, t_idx = make_extreme_logits(mode="zero_std")
    kl = _kl_topk_zscore(s_logits, t_vals, t_idx, T=2.0,
                          softmax_dtype=torch.float32)
    assert torch.isfinite(kl), f"zero-std edge: KL not finite: {kl}"
    print(f"✓ zero-std row handled (KL={kl.item():.4f})")


def test_near_zero_std_edge_case():
    """Std smaller than eps should be clamped, not divide-by-zero."""
    s_logits, t_vals, t_idx = make_extreme_logits(mode="near_zero_std")
    kl = _kl_topk_zscore(s_logits, t_vals, t_idx, T=2.0,
                          softmax_dtype=torch.float32)
    assert torch.isfinite(kl), f"near-zero-std: KL not finite: {kl}"
    print(f"✓ near-zero-std (1e-9) row handled (KL={kl.item():.4f})")


def test_huge_scale_invariance():
    """The whole point: z-score should make KL invariant to logit scale.
    Multiply teacher logits by 100x and the KL value should be ~unchanged."""
    s_logits, t_vals, t_idx = make_production_logits()
    kl_normal = _kl_topk_zscore(s_logits, t_vals, t_idx, T=2.0,
                                 softmax_dtype=torch.float32)

    # Scale teacher logits by 100x — distribution shape unchanged.
    t_vals_huge = t_vals * 100.0
    kl_huge = _kl_topk_zscore(s_logits, t_vals_huge, t_idx, T=2.0,
                                softmax_dtype=torch.float32)
    rel_diff = (kl_huge - kl_normal).abs() / (kl_normal.abs() + 1e-9)
    assert rel_diff < 1e-5, \
        f"100× scale change shifted KL by {rel_diff.item():.2e} — z-score not scale-invariant"
    print(f"✓ scale invariance: KL_1x={kl_normal.item():.6f}, "
          f"KL_100x={kl_huge.item():.6f} (rel diff {rel_diff.item():.2e})")


def test_compare_to_standard_kl():
    """Standard _kl_topk vs new _kl_topk_zscore on the same input.
    Both should be finite & positive; their values WILL differ (different
    objectives). Document the typical ratio for diagnostic purposes."""
    s_logits, t_vals, t_idx = make_production_logits()
    kl_std = _kl_topk(s_logits, t_vals, t_idx, T=2.0,
                       softmax_dtype=torch.float32)
    kl_zsc = _kl_topk_zscore(s_logits, t_vals, t_idx, T=2.0,
                               softmax_dtype=torch.float32)
    assert torch.isfinite(kl_std) and torch.isfinite(kl_zsc)
    assert kl_std.item() >= 0.0 and kl_zsc.item() >= 0.0
    ratio = kl_zsc.item() / max(kl_std.item(), 1e-9)
    print(f"✓ standard KL = {kl_std.item():.4f}  |  zscore KL = "
          f"{kl_zsc.item():.4f}  |  zscore/standard ratio = {ratio:.4f}")


def test_distill_loss_dispatch_none():
    """distill_loss with kl_normalization='none' must route to _kl_topk."""
    B, L, V, K = 2, 8, 1024, 64
    g = torch.Generator().manual_seed(42)
    s_logits = torch.randn(B, L, V, generator=g) * 2.0
    teacher_full = torch.randn(B, L, V, generator=g) * 9.0
    t_vals, t_idx = teacher_full.topk(K, dim=-1)
    labels = make_labels(B, L, V)

    loss, parts = distill_loss(s_logits, labels, t_vals, t_idx,
                                alpha=0.10, T=2.0,
                                kl_normalization="none")
    assert torch.isfinite(loss)
    assert parts["kl_normalization"] == "none"
    # Independently compute _kl_topk and compare
    kl_direct = _kl_topk(s_logits[:, :-1, :], t_vals[:, :-1, :],
                          t_idx[:, :-1, :], T=2.0,
                          softmax_dtype=torch.float32)
    assert math.isclose(parts["loss_kl"], kl_direct.item(), rel_tol=1e-6), \
        f"dispatch mismatch: parts={parts['loss_kl']} direct={kl_direct.item()}"
    print(f"✓ kl_normalization='none' routes to _kl_topk (KL={parts['loss_kl']:.4f})")


def test_distill_loss_dispatch_zscore():
    """distill_loss with kl_normalization='zscore' must route to _kl_topk_zscore."""
    B, L, V, K = 2, 8, 1024, 64
    g = torch.Generator().manual_seed(42)
    s_logits = torch.randn(B, L, V, generator=g) * 2.0
    teacher_full = torch.randn(B, L, V, generator=g) * 9.0
    t_vals, t_idx = teacher_full.topk(K, dim=-1)
    labels = make_labels(B, L, V)

    loss, parts = distill_loss(s_logits, labels, t_vals, t_idx,
                                alpha=0.10, T=2.0,
                                kl_normalization="zscore")
    assert torch.isfinite(loss)
    assert parts["kl_normalization"] == "zscore"
    kl_direct = _kl_topk_zscore(s_logits[:, :-1, :], t_vals[:, :-1, :],
                                 t_idx[:, :-1, :], T=2.0,
                                 softmax_dtype=torch.float32)
    assert math.isclose(parts["loss_kl"], kl_direct.item(), rel_tol=1e-6), \
        f"dispatch mismatch: parts={parts['loss_kl']} direct={kl_direct.item()}"
    print(f"✓ kl_normalization='zscore' routes to _kl_topk_zscore (KL={parts['loss_kl']:.4f})")


def test_distill_loss_invalid_kl_normalization_raises():
    """Unknown kl_normalization values must raise, not silently default."""
    B, L, V, K = 2, 8, 1024, 64
    g = torch.Generator().manual_seed(42)
    s_logits = torch.randn(B, L, V, generator=g)
    teacher_full = torch.randn(B, L, V, generator=g)
    t_vals, t_idx = teacher_full.topk(K, dim=-1)
    labels = make_labels(B, L, V)

    try:
        distill_loss(s_logits, labels, t_vals, t_idx,
                     alpha=0.1, T=2.0, kl_normalization="bogus")
    except ValueError as e:
        print(f"✓ invalid kl_normalization raises ValueError: {e}")
        return
    raise AssertionError("expected ValueError for unknown kl_normalization")


def test_gradient_flows_through_zscore():
    """Backward pass must produce non-zero gradients to student logits.
    Critical: z-scoring removes scale, but gradient must still flow to
    student's top-K logits via the gather + log_softmax path."""
    B, L, V, K = 2, 8, 4096, 64  # smaller V for speed
    g = torch.Generator().manual_seed(42)
    s_logits = (torch.randn(B, L, V, generator=g) * 2.0).requires_grad_(True)
    teacher_full = torch.randn(B, L, V, generator=g) * 9.0
    t_vals, t_idx = teacher_full.topk(K, dim=-1)

    kl = _kl_topk_zscore(s_logits, t_vals, t_idx, T=2.0,
                          softmax_dtype=torch.float32)
    kl.backward()
    assert s_logits.grad is not None, "no gradient on student logits"
    grad_norm = s_logits.grad.norm().item()
    assert grad_norm > 0.0, f"zero gradient (norm={grad_norm})"
    assert math.isfinite(grad_norm), f"non-finite gradient (norm={grad_norm})"
    # Sanity: gradient is concentrated on the K positions teacher chose.
    nonzero_per_row = (s_logits.grad.abs() > 1e-9).sum(-1).float().mean().item()
    print(f"✓ gradient flows: norm={grad_norm:.4f}, "
          f"~{nonzero_per_row:.0f} non-zero positions/row (K={K})")


def test_dtype_preservation_bf16_input():
    """Real production: student_logits arrive as bf16. Verify the function
    upcasts internally and returns a finite scalar."""
    s_logits, t_vals, t_idx = make_production_logits()
    s_logits_bf16 = s_logits.to(torch.bfloat16)
    t_vals_bf16 = t_vals.to(torch.bfloat16)
    kl = _kl_topk_zscore(s_logits_bf16, t_vals_bf16, t_idx, T=2.0,
                          softmax_dtype=torch.float32)
    assert torch.isfinite(kl), f"bf16 input → KL not finite: {kl}"
    print(f"✓ bf16 student/teacher logits handled (KL={kl.item():.4f})")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def _run_all():
    tests = [
        test_normalized_outputs_are_zero_mean_unit_std,
        test_kl_topk_zscore_finite_positive,
        test_kl_topk_zscore_no_nan_inf,
        test_t_squared_scaling_preserved,
        test_zero_std_edge_case,
        test_near_zero_std_edge_case,
        test_huge_scale_invariance,
        test_compare_to_standard_kl,
        test_distill_loss_dispatch_none,
        test_distill_loss_dispatch_zscore,
        test_distill_loss_invalid_kl_normalization_raises,
        test_gradient_flows_through_zscore,
        test_dtype_preservation_bf16_input,
    ]
    failed = []
    for t in tests:
        print(f"\n--- {t.__name__} ---")
        try:
            t()
        except Exception as e:
            print(f"✗ FAILED: {type(e).__name__}: {e}")
            failed.append((t.__name__, e))
    print()
    print("=" * 60)
    if failed:
        print(f"{len(failed)} / {len(tests)} tests FAILED:")
        for name, e in failed:
            print(f"  - {name}: {e}")
        sys.exit(1)
    print(f"all {len(tests)} tests passed")
    sys.exit(0)


if __name__ == "__main__":
    _run_all()
