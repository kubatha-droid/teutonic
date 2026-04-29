"""Shape + numerics smoke for distill_v1.distill_loss.

Covered:
  - shapes + backward path
  - optional king-anchor term adds a positive contribution
  - top-K KL with K=V equals reference full-vocab KL (correctness anchor)
"""

import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch
import torch.nn.functional as F

from distill_v1.distill_loss import distill_loss


def test_shapes_and_backward():
    torch.manual_seed(0)
    B, T, V, K = 2, 16, 256, 8
    student_logits = torch.randn(B, T, V, requires_grad=True)
    labels = torch.randint(0, V, (B, T))
    teacher_logits = torch.randn(B, T, V)
    t_v, t_i = teacher_logits.topk(K, dim=-1)

    loss, parts = distill_loss(
        student_logits, labels, t_v, t_i,
        alpha=0.9, T=2.0,
    )
    assert loss.shape == (), f"expected scalar, got {loss.shape}"
    assert torch.isfinite(loss), f"non-finite loss {loss}"
    loss.backward()
    assert student_logits.grad is not None
    assert torch.isfinite(student_logits.grad).all()
    for k in ("loss", "loss_kl", "loss_nll", "loss_anchor"):
        assert k in parts
    assert parts["loss_anchor"] == 0.0
    print("  test_shapes_and_backward OK")


def test_king_anchor_contributes():
    torch.manual_seed(1)
    B, T, V, K = 2, 16, 256, 8
    student_logits = torch.randn(B, T, V, requires_grad=True)
    labels = torch.randint(0, V, (B, T))
    t_v, t_i = torch.randn(B, T, V).topk(K, dim=-1)
    k_v, k_i = torch.randn(B, T, V).topk(K, dim=-1)

    loss, parts = distill_loss(
        student_logits, labels, t_v, t_i,
        alpha=0.9, T=2.0,
        king_topk_vals=k_v, king_topk_idx=k_i,
        beta=0.05, T_king=1.0,
    )
    assert torch.isfinite(loss)
    assert parts["loss_anchor"] > 0.0, \
        f"anchor term should be positive, got {parts['loss_anchor']}"
    print("  test_king_anchor_contributes OK")


def test_topk_equals_full_vocab_when_k_equals_v():
    """With K=V, top-K KL should equal the full-vocab KL reference."""
    torch.manual_seed(2)
    B, T, V = 2, 4, 16
    student_logits = torch.randn(B, T, V, requires_grad=True)
    labels = torch.randint(0, V, (B, T))
    teacher_logits = torch.randn(B, T, V)
    t_v, t_i = teacher_logits.topk(V, dim=-1)

    loss_tk, _ = distill_loss(
        student_logits, labels, t_v, t_i,
        alpha=1.0, T=2.0,
    )

    T_ = 2.0
    s = student_logits[:, :-1, :].float() / T_
    t_ = teacher_logits[:, :-1, :].float() / T_
    sp = F.log_softmax(s, dim=-1)
    tp = F.log_softmax(t_, dim=-1)
    pe = tp.exp()
    kl_per_pos = (pe * (tp - sp)).sum(dim=-1)
    ref = (kl_per_pos * (T_ * T_)).mean()

    assert torch.allclose(loss_tk, ref, atol=1e-4), \
        f"top-K K=V mismatch: got {loss_tk.item()} vs ref {ref.item()}"
    print("  test_topk_equals_full_vocab_when_k_equals_v OK")


def test_nll_only_matches_cross_entropy():
    """alpha=0, beta=0 → loss == standard CE on shifted positions."""
    torch.manual_seed(3)
    B, T, V, K = 2, 8, 64, 4
    student_logits = torch.randn(B, T, V, requires_grad=True)
    labels = torch.randint(0, V, (B, T))
    t_v, t_i = torch.randn(B, T, V).topk(K, dim=-1)

    loss, parts = distill_loss(
        student_logits, labels, t_v, t_i,
        alpha=0.0, T=2.0,
    )
    ref = F.cross_entropy(
        student_logits[:, :-1, :].reshape(-1, V).float(),
        labels[:, :-1].reshape(-1),
    )
    assert torch.allclose(loss, ref, atol=1e-5), \
        f"alpha=0 loss should equal CE: {loss.item()} vs {ref.item()}"
    print("  test_nll_only_matches_cross_entropy OK")


if __name__ == "__main__":
    test_shapes_and_backward()
    test_king_anchor_contributes()
    test_topk_equals_full_vocab_when_k_equals_v()
    test_nll_only_matches_cross_entropy()
    print("all pass")
