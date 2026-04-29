"""Unit tests for submit_trained.py tied-embedding normalization and upload gate.

Prevents the Run 1 iris-999 carryover bug: source king config had
tie_word_embeddings=false, which, if passed through, ships a challenger whose
validator-side lm_head is random = ~12 nats = guaranteed crown loss.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

# Import the module under test. Add /root/teutonic to sys.path in tests run
# from elsewhere; no-op when already on path.
_TEUTONIC = Path(__file__).resolve().parent.parent
if str(_TEUTONIC) not in sys.path:
    sys.path.insert(0, str(_TEUTONIC))

import submit_trained as mod  # noqa: E402


VOCAB = 256
HIDDEN = 32


def _write_tiny_model(stage: Path, include_lm_head: bool,
                     lm_head_shape: tuple[int, int] | None = None) -> None:
    """Write a tiny model.safetensors with embed_tokens and optionally lm_head."""
    sd: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.zeros((VOCAB, HIDDEN), dtype=torch.bfloat16),
        # One extra tensor so the file has >1 entry and isn't degenerate.
        "model.layers.0.input_layernorm.weight": torch.ones((HIDDEN,), dtype=torch.bfloat16),
    }
    if include_lm_head:
        shape = lm_head_shape or (VOCAB, HIDDEN)
        sd["lm_head.weight"] = torch.zeros(shape, dtype=torch.bfloat16)
    save_file(sd, str(stage / "model.safetensors"))


def _write_config(stage: Path, tie: bool) -> None:
    cfg = {
        "architectures": ["Gemma4ForCausalLM"],
        "hidden_size": HIDDEN,
        "vocab_size": VOCAB,
        "tie_word_embeddings": tie,
    }
    (stage / "config.json").write_text(json.dumps(cfg, indent=2))


# ---- normalize_staged_tie_embedding ----------------------------------------


def test_normalize_forces_tie_true_when_source_false(tmp_path: Path) -> None:
    """iris-999 case: source king has tie=false. Must force tie=true in staged
    config AND strip lm_head.weight from challenger."""
    _write_config(tmp_path, tie=False)
    _write_tiny_model(tmp_path, include_lm_head=True)

    summary = mod.normalize_staged_tie_embedding(tmp_path)

    assert summary["source_tie"] is False
    assert summary["dropped"] == ["lm_head.weight"]

    staged_cfg = json.loads((tmp_path / "config.json").read_text())
    assert staged_cfg["tie_word_embeddings"] is True, \
        "staged config must have tie=True even when source had tie=false"

    from safetensors import safe_open
    with safe_open(str(tmp_path / "model.safetensors"), framework="pt") as f:
        keys = set(f.keys())
    assert "lm_head.weight" not in keys, "lm_head must be stripped for tied layout"
    assert "model.embed_tokens.weight" in keys


def test_normalize_passes_through_when_source_true_and_already_stripped(tmp_path: Path) -> None:
    """Expected common path: source tie=true and lm_head already stripped
    at save time. Normalizer should be a no-op (besides re-writing config)."""
    _write_config(tmp_path, tie=True)
    _write_tiny_model(tmp_path, include_lm_head=False)

    summary = mod.normalize_staged_tie_embedding(tmp_path)

    assert summary["source_tie"] is True
    assert summary["dropped"] == []
    staged_cfg = json.loads((tmp_path / "config.json").read_text())
    assert staged_cfg["tie_word_embeddings"] is True


def test_normalize_refuses_when_embed_missing(tmp_path: Path) -> None:
    """Re-tie on download needs embed_tokens; refuse if absent."""
    _write_config(tmp_path, tie=False)
    # Write a model with only lm_head, no embed_tokens — broken state.
    sd = {"lm_head.weight": torch.zeros((VOCAB, HIDDEN), dtype=torch.bfloat16)}
    save_file(sd, str(tmp_path / "model.safetensors"))

    with pytest.raises(AssertionError, match="embed_tokens.weight missing"):
        mod.normalize_staged_tie_embedding(tmp_path)


def test_normalize_refuses_shape_mismatch(tmp_path: Path) -> None:
    """lm_head and embed_tokens with different shapes can't be tied."""
    _write_config(tmp_path, tie=False)
    _write_tiny_model(tmp_path, include_lm_head=True,
                     lm_head_shape=(VOCAB + 1, HIDDEN))  # off-by-one vocab

    with pytest.raises(AssertionError, match="shapes differ"):
        mod.normalize_staged_tie_embedding(tmp_path)


# ---- assert_upload_safe ----------------------------------------------------


def test_assert_upload_safe_passes_after_normalize(tmp_path: Path) -> None:
    """After normalize, upload gate must pass."""
    _write_config(tmp_path, tie=False)
    _write_tiny_model(tmp_path, include_lm_head=True)
    mod.normalize_staged_tie_embedding(tmp_path)
    mod.assert_upload_safe(tmp_path)  # must not raise


def test_assert_upload_safe_refuses_tie_false(tmp_path: Path) -> None:
    """If something bypasses normalize and config has tie=false, refuse."""
    _write_config(tmp_path, tie=False)
    _write_tiny_model(tmp_path, include_lm_head=False)
    with pytest.raises(AssertionError, match="tie_word_embeddings"):
        mod.assert_upload_safe(tmp_path)


def test_assert_upload_safe_refuses_missing_embed(tmp_path: Path) -> None:
    _write_config(tmp_path, tie=True)
    sd = {"lm_head.weight": torch.zeros((VOCAB, HIDDEN), dtype=torch.bfloat16)}
    save_file(sd, str(tmp_path / "model.safetensors"))
    with pytest.raises(AssertionError, match="embed_tokens.weight absent"):
        mod.assert_upload_safe(tmp_path)


def test_assert_upload_safe_refuses_missing_config(tmp_path: Path) -> None:
    _write_tiny_model(tmp_path, include_lm_head=False)
    with pytest.raises(AssertionError, match="config.json missing"):
        mod.assert_upload_safe(tmp_path)


def test_end_to_end_iris_999_regression(tmp_path: Path) -> None:
    """The exact regression: staged dir starts as if copied from a tie=false
    king with lm_head present. After normalize + assert, we must be
    ship-shape: tie=true, lm_head stripped, gate PASS."""
    _write_config(tmp_path, tie=False)
    _write_tiny_model(tmp_path, include_lm_head=True)

    mod.normalize_staged_tie_embedding(tmp_path)
    mod.assert_upload_safe(tmp_path)

    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["tie_word_embeddings"] is True
    from safetensors import safe_open
    with safe_open(str(tmp_path / "model.safetensors"), framework="pt") as f:
        assert "lm_head.weight" not in set(f.keys())
        assert "model.embed_tokens.weight" in set(f.keys())



# ---- sanitization hardening (added in step 14a-pre) ------------------------


def test_normalize_strips_leaky_config_keys(tmp_path: Path) -> None:
    """Leaky HF-injected config keys must be stripped during normalization
    (Gap A): _name_or_path exposes operator filesystem layout, _commit_hash
    reveals which exact king revision we trained from, etc.
    """
    cfg = {
        "architectures": ["Gemma4ForCausalLM"],
        "hidden_size": HIDDEN,
        "vocab_size": VOCAB,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        # Leaky keys (all 7 in LEAKY_CONFIG_KEYS):
        "_name_or_path": "/root/teutonic/king_cache/iris-999@deadbeef",
        "_commit_hash": "deadbeefcafebabe1234567890abcdef12345678",
        "_attn_implementation_internal": "flash_attention_2",
        "transformers_version": "5.5.4",
        "auto_map": {"AutoConfig": "configuration_iris.IrisConfig"},
        "_diffusers_version": "0.0.0",
        "_pipeline_tag": "text-generation",
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg, indent=2))
    _write_tiny_model(tmp_path, include_lm_head=False)

    summary = mod.normalize_staged_tie_embedding(tmp_path)

    out_cfg = json.loads((tmp_path / "config.json").read_text())
    # All leaky keys stripped
    for k in mod.LEAKY_CONFIG_KEYS:
        assert k not in out_cfg, f"leaky key {k!r} survived normalize"
    # Non-leaky keys preserved (incl. tie_word_embeddings forced True)
    assert out_cfg["architectures"] == ["Gemma4ForCausalLM"]
    assert out_cfg["hidden_size"] == HIDDEN
    assert out_cfg["vocab_size"] == VOCAB
    assert out_cfg["torch_dtype"] == "bfloat16"
    assert out_cfg["tie_word_embeddings"] is True
    # Summary reports what was dropped
    assert "dropped_config_keys" in summary
    assert set(summary["dropped_config_keys"]) == set(mod.LEAKY_CONFIG_KEYS)


def test_assert_upload_safe_refuses_safetensors_metadata(tmp_path: Path) -> None:
    """Upload aborts if any *.safetensors in stage carries header metadata
    (Gap B). Defends against future code accidentally introducing a metadata
    leak vector."""
    _write_config(tmp_path, tie=True)
    # Write a safetensors file WITH non-empty header metadata.
    sd = {
        "model.embed_tokens.weight": torch.zeros((VOCAB, HIDDEN), dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.ones((HIDDEN,), dtype=torch.bfloat16),
    }
    save_file(sd, str(tmp_path / "model.safetensors"),
              metadata={"step": "12345", "loss": "2.51"})

    with pytest.raises(AssertionError, match="header metadata"):
        mod.assert_upload_safe(tmp_path)
