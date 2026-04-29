"""Unit tests for probe_check.trainability_probe.

Cases 2-4 from the preflight doc (adversarial reparam, non-finite,
parameter restoration). Case 1 (seed king passes) is an integration
test that requires HF_TOKEN + GPU; skipped here and exercised live by
the Phase 1 preflight command."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from probe_check import trainability_probe


# --------------------------------------------------------------------------
# Minimal causal LM with RMSNorm -> Linear blocks (exactly the structure
# the reparameterization trick exploits).
# --------------------------------------------------------------------------

class _TinyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 64, hidden: int = 16, n_layers: int = 2):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=vocab_size)
        self.embed = nn.Embedding(vocab_size, hidden)
        # RMSNorm -> Linear pair, repeated. This is the attack surface
        # for the (gamma, W) -> (alpha*gamma, W/alpha) reparam.
        self.blocks = nn.ModuleList()
        for _ in range(n_layers):
            self.blocks.append(nn.RMSNorm(hidden))
            self.blocks.append(nn.Linear(hidden, hidden, bias=False))
        self.final_norm = nn.RMSNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)
        # Initialize so forward loss is finite and nontrivial.
        for p in self.parameters():
            if p.requires_grad and p.ndim >= 2:
                nn.init.normal_(p, mean=0.0, std=0.02)

    def forward(self, input_ids):
        x = self.embed(input_ids)
        for layer in self.blocks:
            x = layer(x)
        x = self.final_norm(x)
        logits = self.lm_head(x)
        return SimpleNamespace(logits=logits)


def _new_model():
    torch.manual_seed(0)
    return _TinyCausalLM()


# --------------------------------------------------------------------------
# Case 4: parameter restoration (run first — it's a precondition for 2/3)
# --------------------------------------------------------------------------

def test_probe_restores_parameters_bit_identically():
    model = _new_model()
    snapshot = {n: p.data.clone() for n, p in model.named_parameters()}
    _ = trainability_probe(model)
    for n, p in model.named_parameters():
        assert torch.equal(p.data, snapshot[n]), (
            f"parameter {n} was not restored bit-identically after probe"
        )


def test_probe_restores_parameters_on_non_finite_result():
    """Restoration must happen even when the probe returns ok=False."""
    model = _new_model()
    # Inject an inf so loss_before will be non-finite.
    with torch.no_grad():
        model.embed.weight[0, 0] = float("inf")
    snapshot = {n: p.data.clone() for n, p in model.named_parameters()}
    result = trainability_probe(model)
    assert result["ok"] is False
    for n, p in model.named_parameters():
        # NaN != NaN so equal(A, A) returns False where there are NaNs.
        # Use an exact-bits check via bitwise equivalence of bf16/fp32 bytes.
        before = snapshot[n]
        after = p.data
        if torch.isnan(before).any() or torch.isinf(before).any():
            # Preserved weirdness must still round-trip.
            assert (torch.isnan(before) == torch.isnan(after)).all()
            assert (torch.isinf(before) == torch.isinf(after)).all()
            finite_mask = torch.isfinite(before)
            assert torch.equal(before[finite_mask], after[finite_mask])
        else:
            assert torch.equal(before, after), f"{n} not restored"


# --------------------------------------------------------------------------
# Case 2: adversarial reparameterization -> probe rejects
# --------------------------------------------------------------------------

def test_probe_rejects_reparameterization_trick():
    """Apply (gamma, W) -> (alpha*gamma, W/alpha) to every RMSNorm/Linear
    pair in the model. Forward is preserved, but one SGD step at PROBE_LR
    explodes because gradients on W scale by alpha at each layer (compound
    across the depth of the net), so the effective step size is alpha^2
    times normal. alpha=1e4 is well past the probe's rejection threshold."""
    model = _new_model()
    alpha = 1e4
    with torch.no_grad():
        # Every (RMSNorm, Linear) pair in the block list.
        for i in range(0, len(model.blocks), 2):
            model.blocks[i].weight.mul_(alpha)      # RMSNorm gamma
            model.blocks[i + 1].weight.div_(alpha)  # Linear W
        # Also the output-side pair (final_norm -> lm_head).
        model.final_norm.weight.mul_(alpha)
        model.lm_head.weight.div_(alpha)

    result = trainability_probe(model)
    assert result["ok"] is False, (
        f"probe should reject reparameterized model; got {result}"
    )
    assert "loss_explosion" in (result["reason"] or "") or \
           "non_finite" in (result["reason"] or ""), (
        f"unexpected rejection reason: {result['reason']}"
    )


# --------------------------------------------------------------------------
# Case 3: non-finite weight -> probe rejects with loss_before_non_finite
# --------------------------------------------------------------------------

def test_probe_rejects_non_finite_weights():
    model = _new_model()
    with torch.no_grad():
        # Inject inf into a Linear weight — guaranteed to make forward
        # pass produce a non-finite loss.
        model.lm_head.weight[0, 0] = float("inf")
    result = trainability_probe(model)
    assert result["ok"] is False
    assert result["reason"] is not None
    assert "non_finite" in result["reason"], (
        f"expected 'non_finite' in reason, got: {result['reason']}"
    )


def test_probe_rejects_nan_weights():
    model = _new_model()
    with torch.no_grad():
        model.lm_head.weight[0, 0] = float("nan")
    result = trainability_probe(model)
    assert result["ok"] is False
    assert "non_finite" in (result["reason"] or "")


# --------------------------------------------------------------------------
# Positive: honest model passes
# --------------------------------------------------------------------------

def test_probe_accepts_honest_tiny_model():
    """An honestly-initialized tiny model should pass the probe: delta is
    small (model barely moves under LR=1e-5) so explosion thresholds don't
    trip, and loss stays finite."""
    model = _new_model()
    result = trainability_probe(model)
    assert result["ok"] is True, f"honest tiny model rejected: {result}"
    assert abs(result["delta"]) < 1.0, (
        f"honest model delta too large: {result['delta']}"
    )


# --------------------------------------------------------------------------
# Probe thresholds — sanity-check the env-var plumbing
# --------------------------------------------------------------------------

def test_probe_constants_match_validator_defaults():
    """The five critical thresholds must match the pinned validator.
    Drift here would silently make this gate meaningless."""
    from probe_check import (
        PROBE_LR,
        PROBE_BATCH,
        PROBE_SEQ_LEN,
        PROBE_LOSS_DELTA_ABS,
        PROBE_LOSS_DELTA_REL,
        PROBE_SEED,
    )
    assert PROBE_LR == 1e-5
    assert PROBE_BATCH == 4
    assert PROBE_SEQ_LEN == 256
    assert PROBE_LOSS_DELTA_ABS == 5.0
    assert PROBE_LOSS_DELTA_REL == 2.0
    assert PROBE_SEED == 0xC0FFEE == 12648430
