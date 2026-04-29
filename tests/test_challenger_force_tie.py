"""Regression: load_challenger_from_local must force tie_word_embeddings=True
on the challenger build config regardless of the king config.

Our submission format always strips lm_head.weight. If we ever probe against
a king whose config says tie=false (e.g., iris-999), the challenger would be
built untied and its lm_head would stay randomly initialised at load, making
the probe meaningless. The patch at eval_vs_king.py:~85 overrides the copied
config's tie flag before model construction.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

if "/root/teutonic" not in sys.path:
    sys.path.insert(0, "/root/teutonic")

import eval_vs_king


class _StubCfg:
    """Config that records every write to `tie_word_embeddings` and
    `attn_implementation` so the test can verify the patch fired."""

    def __init__(self, tie: bool, vocab: int = 64):
        self.tie_word_embeddings = tie
        self.attn_implementation = "sdpa"
        self.vocab_size = vocab

    # Mimic HF Config API used by the loader.
    def to_dict(self):
        return {
            "tie_word_embeddings": self.tie_word_embeddings,
            "attn_implementation": self.attn_implementation,
            "vocab_size": self.vocab_size,
        }

    @classmethod
    def from_dict(cls, d):
        c = cls(d["tie_word_embeddings"], d.get("vocab_size", 64))
        c.attn_implementation = d.get("attn_implementation", "sdpa")
        return c


class _StubModel:
    """Stand-in for AutoModelForCausalLM built from the stubbed config.
    Records the config it was built with; trivial forward."""

    def __init__(self, config: _StubCfg):
        self.config = config
        self._p = torch.zeros(1)

    @classmethod
    def from_config(cls, config, **_kwargs):
        return cls(config)

    def load_state_dict(self, sd, strict=False):
        # Report empty missing/unexpected so the loader moves on.
        return SimpleNamespace(missing_keys=[], unexpected_keys=[])

    def to(self, _device):
        return self

    def eval(self):
        return self

    def __call__(self, *_args, **_kwargs):
        return SimpleNamespace(logits=None)


def _install_stubs(monkeypatch, king_tie: bool):
    """load_challenger_from_local does deferred `from transformers import
    AutoConfig, AutoModelForCausalLM` inside the function body, so we have
    to patch transformers at the module level (pre-deferred-import). Same
    for safetensors.torch.load_file."""
    king_cfg = _StubCfg(tie=king_tie)
    import transformers

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained",
                        classmethod(lambda cls, *a, **kw: king_cfg))
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_config",
                        classmethod(lambda cls, config, **kw: _StubModel(config)))

    import safetensors.torch as st_torch
    monkeypatch.setattr(st_torch, "load_file", lambda _p, device="cpu": {})
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)


def test_challenger_force_tie_when_king_has_tie_false(tmp_path, monkeypatch):
    """Repro of the iris-999 scenario: king config says tie=false, challenger
    MUST still be built with tie=true so its missing lm_head re-ties."""
    _install_stubs(monkeypatch, king_tie=False)
    # Write a dummy safetensors file just so the path exists.
    stub_path = tmp_path / "dummy.safetensors"
    save_file({"model.embed_tokens.weight": torch.zeros(4, 4)}, str(stub_path))

    model = eval_vs_king.load_challenger_from_local(
        str(stub_path), config_from="iris-999/whatever",
        device="cpu", revision=None)
    assert model.config.tie_word_embeddings is True, \
        (f"challenger built with tie={model.config.tie_word_embeddings}; "
         f"must be forced True regardless of king's tie setting")


def test_challenger_tie_stays_true_when_king_already_tie_true(tmp_path, monkeypatch):
    """Normal path (seed429-style king): king tie=True → challenger tie=True.
    No change from pre-patch behavior, guards against regression."""
    _install_stubs(monkeypatch, king_tie=True)
    stub_path = tmp_path / "dummy.safetensors"
    save_file({"model.embed_tokens.weight": torch.zeros(4, 4)}, str(stub_path))

    model = eval_vs_king.load_challenger_from_local(
        str(stub_path), config_from="seed429/Teutonic-III-9",
        device="cpu", revision=None)
    assert model.config.tie_word_embeddings is True
