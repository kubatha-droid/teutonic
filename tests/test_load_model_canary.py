"""Tests for load_model's attn_implementation fallback.

Regression guard: 2026-04-24 00:12 UTC. Probe against α=0.10 failed with
FA2 head_dim=256 incompatibility during run_bootstrap_test, because
load_model succeeded at LOAD time but the FA kernel only rejects at
runtime. The companion load_challenger_from_local has a canary forward
that catches this; load_model did not. Patch adds the same canary.
"""
from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

if "/root/teutonic" not in sys.path:
    sys.path.insert(0, "/root/teutonic")

import eval_torch


class _StubModel:
    """Minimal stand-in for AutoModelForCausalLM. Raises on forward when
    attn_impl is in `raise_on`."""
    def __init__(self, attn_impl: str, raise_on: set[str]):
        self.attn_impl = attn_impl
        self._raise_on = raise_on
        self.config = SimpleNamespace(vocab_size=64)
        # Real PyTorch modules have these; load_model calls them at the end.
        self._p = torch.zeros(1)

    def __call__(self, *_args, **_kwargs):
        if self.attn_impl in self._raise_on:
            raise RuntimeError(
                f"FlashAttention forward only supports head dimension at most 256"
                if self.attn_impl == "flash_attention_2"
                else f"{self.attn_impl} broken")
        return SimpleNamespace(logits=None)

    def eval(self):
        return self

    def parameters(self):
        return [self._p]


def _install_stub(monkeypatch, raise_on: set[str], call_log: list[str]):
    def fake_from_pretrained(*_args, **kwargs):
        impl = kwargs.get("attn_implementation")
        call_log.append(impl)
        return _StubModel(impl, raise_on)

    # eval_torch did `from transformers import AutoModelForCausalLM` at module
    # top, so the symbol lives in the eval_torch namespace.
    monkeypatch.setattr(eval_torch, "AutoModelForCausalLM",
                        SimpleNamespace(from_pretrained=fake_from_pretrained))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)


def test_canary_falls_back_when_fa2_fails_at_forward_time(monkeypatch):
    """FA2 loads but raises on forward → load_model must fall through to SDPA."""
    calls: list[str] = []
    _install_stub(monkeypatch, raise_on={"flash_attention_2"}, call_log=calls)
    model = eval_torch.load_model("fake-repo", device=torch.device("cpu"))
    assert calls == ["flash_attention_2", "sdpa"], \
        f"expected FA2 then SDPA, got {calls}"
    assert model.attn_impl == "sdpa"


def test_canary_falls_back_to_eager_when_fa2_and_sdpa_fail(monkeypatch):
    calls: list[str] = []
    _install_stub(monkeypatch,
                  raise_on={"flash_attention_2", "sdpa"},
                  call_log=calls)
    model = eval_torch.load_model("fake-repo", device=torch.device("cpu"))
    assert calls == ["flash_attention_2", "sdpa", "eager"]
    assert model.attn_impl == "eager"


def test_all_attn_impls_fail_raises(monkeypatch):
    """When every attn implementation fails → explicit RuntimeError, no
    silent None return."""
    calls: list[str] = []
    _install_stub(monkeypatch,
                  raise_on={"flash_attention_2", "sdpa", "eager"},
                  call_log=calls)
    with pytest.raises(RuntimeError, match="every attn_implementation failed"):
        eval_torch.load_model("fake-repo", device=torch.device("cpu"))
    assert calls == ["flash_attention_2", "sdpa", "eager"]


def test_fa2_works_no_fallback(monkeypatch):
    """If FA2 loads and passes canary, load_model must NOT waste time trying
    SDPA/eager — stops at first success."""
    calls: list[str] = []
    _install_stub(monkeypatch, raise_on=set(), call_log=calls)
    model = eval_torch.load_model("fake-repo", device=torch.device("cpu"))
    assert calls == ["flash_attention_2"]
    assert model.attn_impl == "flash_attention_2"
