"""Tests for config_loader.py.

Required tests per Step 15 spec:
  1. tie_word_embeddings sanitization survives YAML override merge
  2. Hybrid VIII config round-trip (run_template.yaml expresses VIII)
  3. CLI > env > YAML default precedence on TEUTONIC_RUN_DIR
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

_TEUTONIC = Path(__file__).resolve().parent.parent
if str(_TEUTONIC) not in sys.path:
    sys.path.insert(0, str(_TEUTONIC))

from config_loader import (  # noqa: E402
    apply_hardware_overrides,
    expand_vars,
    load_run_config,
    load_run_config_from_string,
    resolve_teutonic_run_dir,
    validate_no_gate_keys,
    validate_no_tie_flip,
)


# ----------------------------------------------------------------------------
# Required test 1: tie_word_embeddings sanitization survives YAML merge
# ----------------------------------------------------------------------------


def test_tie_word_embeddings_cannot_be_flipped_via_yaml():
    """YAML must not be able to introduce tie_word_embeddings=False at any
    nesting level. Submission pipeline already forces tie=True via
    submit_trained.normalize_staged_tie_embedding; this is the YAML
    boundary's defensive layer.
    """
    bad_yaml = """
model:
  tie_word_embeddings: false
"""
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        load_run_config_from_string(bad_yaml, arch=None)


def test_tie_word_embeddings_false_at_any_nesting_level_rejected():
    """The walk traverses ALL nesting depth. A flipped tie inside a
    hardware override or a nested dict must still trip the guard."""
    bad_yaml = """
hardware_overrides:
  sm_100:
    tie_word_embeddings: false
"""
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        load_run_config_from_string(bad_yaml, arch=None)


def test_tie_word_embeddings_true_passes_through():
    """tie=True is fine — only False is refused."""
    yaml_str = """
model:
  tie_word_embeddings: true
"""
    cfg = load_run_config_from_string(yaml_str, arch=None)
    assert cfg["model"]["tie_word_embeddings"] is True


def test_tie_flip_validator_unit():
    """Direct unit test of validate_no_tie_flip on a synthetic dict."""
    validate_no_tie_flip({"a": {"b": {"tie_word_embeddings": True}}})  # ok
    with pytest.raises(ValueError):
        validate_no_tie_flip({"a": {"b": {"tie_word_embeddings": False}}})


# ----------------------------------------------------------------------------
# Required test 2: VIII config round-trip
# ----------------------------------------------------------------------------


def test_viii_config_round_trip():
    """run_template.yaml must structurally represent the locked Teutonic-VIII
    config: WSD schedule, AdamW fused=False, FA2 + Liger + compile, token-
    indexed cadence, world-size-invariant settings, R2 durability, the
    coldkey-prefix repo pattern, and the unconst/Teutonic-VIII fallback.

    Schema-level test only — does NOT load the king from HF (offline/CPU
    boxes are expected to pass). Validates that the YAML schema CAN
    express VIII, which is what the Step 15 round-trip requirement asks.
    """
    template_path = _TEUTONIC / "configs" / "run_template.yaml"
    cfg = load_run_config(template_path, arch=None)

    # Run identity
    assert cfg["run"]["hf_account"] == "taoism99"
    assert cfg["run"]["hf_repo_pattern"] == "taoism99/Teutonic-VIII-{prefix}-{suffix}"

    # King fallback (the locked seed)
    assert cfg["king"]["fallback_seed_repo"] == "unconst/Teutonic-VIII"

    # Schedule: WSD, NOT cosine; the locked token horizon
    assert cfg["schedule"]["type"] == "wsd"
    assert cfg["schedule"]["warmup_tokens"] == 500_000_000
    assert cfg["schedule"]["cooldown_tokens"] == 2_000_000_000
    assert cfg["schedule"]["total_tokens"] == 50_000_000_000

    # Optimizer: AdamW with fused=False (mandatory for bf16 + tied embeds)
    assert cfg["optimizer"]["peak_lr"] == 5.0e-5
    assert cfg["optimizer"]["min_lr"] == 5.0e-6
    assert cfg["optimizer"]["weight_decay"] == 0.1
    assert cfg["optimizer"]["betas"] == [0.9, 0.95]
    assert cfg["optimizer"]["grad_clip"] == 1.0
    assert cfg["optimizer"]["fused"] is False, \
        "AdamW fused=True corrupts tied embeddings — must stay False"

    # Batch -- locked from 4xB200 smoke sweep 2026-04-30 (commit 571d2d4):
    # mb=6/accum=3 wins +15.6% throughput vs mb=4/accum=4 with safe
    # 50 GB peak-memory headroom on the 178 GB B200 variant.
    assert cfg["batch"]["micro_batch"] == 6
    assert cfg["batch"]["grad_accum"] == 3
    assert cfg["batch"]["seq_len"] == 2048

    # Attention stack: FA2 + Liger + compile (Qwen3 head_dim=128 sweet spot)
    assert cfg["attention"]["impl"] == "flash_attention_2"
    assert cfg["attention"]["use_liger"] is True
    assert cfg["attention"]["use_compile"] is True

    # Token-indexed cadence (world-size-invariant)
    assert cfg["checkpointing"]["full_every_tokens"] == 250_000_000
    assert cfg["checkpointing"]["submission_every_tokens"] == 500_000_000

    # Durability: R2 enabled, fastest settings
    assert cfg["durability"]["r2"]["enabled"] is True
    assert cfg["durability"]["r2"]["bucket"] == "teutonic3"
    assert cfg["durability"]["r2"]["upload_concurrency"] == 16

    # Hardware overrides: sm_100 (B200) verified end-to-end
    assert "sm_100" in cfg["hardware_overrides"]
    assert cfg["hardware_overrides"]["sm_100"]["impl"] == "flash_attention_2"
    # sm_103 (B300) intentionally absent — runtime sanity check
    assert "sm_103" not in cfg["hardware_overrides"]


# ----------------------------------------------------------------------------
# Required test 3: TEUTONIC_RUN_DIR precedence (CLI > env > YAML default)
# ----------------------------------------------------------------------------


def test_run_dir_precedence_cli_wins_over_env_and_yaml():
    """Explicit CLI flag must beat env var AND yaml default. A stale
    TEUTONIC_RUN_DIR in the operator's shell must not silently capture
    a run that was launched with --teutonic-run-dir."""
    yaml_str = "run:\n  teutonic_run_dir_default: /yaml/default\n"
    cfg = load_run_config_from_string(
        yaml_str,
        cli_run_dir="/cli/wins",
        env={"TEUTONIC_RUN_DIR": "/env/should-lose"},
        arch=None,
    )
    assert cfg["_resolved_teutonic_run_dir"] == "/cli/wins"


def test_run_dir_precedence_env_wins_over_yaml_when_no_cli():
    """Without a CLI flag, env > YAML default. Operators can override a
    checked-in YAML default for their machine without editing the file."""
    yaml_str = "run:\n  teutonic_run_dir_default: /yaml/default\n"
    cfg = load_run_config_from_string(
        yaml_str,
        cli_run_dir=None,
        env={"TEUTONIC_RUN_DIR": "/env/wins"},
        arch=None,
    )
    assert cfg["_resolved_teutonic_run_dir"] == "/env/wins"


def test_run_dir_precedence_yaml_wins_when_no_cli_or_env():
    """When neither CLI nor env is set, the YAML default applies."""
    yaml_str = "run:\n  teutonic_run_dir_default: /yaml/wins\n"
    cfg = load_run_config_from_string(
        yaml_str,
        cli_run_dir=None,
        env={},
        arch=None,
    )
    assert cfg["_resolved_teutonic_run_dir"] == "/yaml/wins"


def test_run_dir_fallback_when_nothing_set():
    """When CLI, env, and YAML are all empty, fall back to the locked default."""
    cfg = load_run_config_from_string(
        "run: {}\n",
        cli_run_dir=None,
        env={},
        arch=None,
    )
    assert cfg["_resolved_teutonic_run_dir"] == "/persistent/teutonic_run"


def test_run_dir_resolver_unit():
    """Direct unit test of resolve_teutonic_run_dir at each precedence level."""
    assert resolve_teutonic_run_dir("/cli", "/env", "/yaml") == "/cli"
    assert resolve_teutonic_run_dir(None, "/env", "/yaml") == "/env"
    assert resolve_teutonic_run_dir(None, None, "/yaml") == "/yaml"
    assert resolve_teutonic_run_dir(None, None, None) == "/persistent/teutonic_run"


# ----------------------------------------------------------------------------
# Variable expansion
# ----------------------------------------------------------------------------


def test_var_expansion_substitutes_teutonic_run_dir_in_paths():
    yaml_str = """
checkpointing:
  out_dir: ${TEUTONIC_RUN_DIR}/checkpoints
submission:
  approval_gate_dir: ${TEUTONIC_RUN_DIR}/gates
"""
    cfg = load_run_config_from_string(
        yaml_str, cli_run_dir="/run", env={}, arch=None,
    )
    assert cfg["checkpointing"]["out_dir"] == "/run/checkpoints"
    assert cfg["submission"]["approval_gate_dir"] == "/run/gates"


def test_var_expansion_substitutes_arbitrary_env_var():
    """Other ${VAR} refs (e.g. R2_ACCOUNT_ID) come from the env mapping."""
    yaml_str = "durability:\n  r2:\n    endpoint: https://${R2_ACCOUNT_ID}.r2.cloudflarestorage.com\n"
    cfg = load_run_config_from_string(
        yaml_str, env={"R2_ACCOUNT_ID": "abc123"}, arch=None,
    )
    assert cfg["durability"]["r2"]["endpoint"] == "https://abc123.r2.cloudflarestorage.com"


def test_unknown_var_left_literal():
    """Unknown ${VAR} refs are left as-is (loud failure downstream beats
    silent empty-string substitution)."""
    yaml_str = "x: ${MISSING_VAR}/foo\n"
    cfg = load_run_config_from_string(yaml_str, env={}, arch=None)
    assert cfg["x"] == "${MISSING_VAR}/foo"


# ----------------------------------------------------------------------------
# Hardware overrides
# ----------------------------------------------------------------------------


def test_hardware_overrides_applied_for_known_arch():
    yaml_str = """
attention:
  impl: sdpa
  use_compile: false
hardware_overrides:
  sm_100:
    impl: flash_attention_2
    use_compile: true
"""
    cfg = load_run_config_from_string(yaml_str, env={}, arch="sm_100")
    assert cfg["attention"]["impl"] == "flash_attention_2"
    assert cfg["attention"]["use_compile"] is True


def test_hardware_overrides_noop_for_unknown_arch():
    """Empty arch entry (e.g. sm_103) means runtime sanity check decides;
    do NOT preemptively disable. apply_hardware_overrides is a no-op."""
    yaml_str = """
attention:
  impl: flash_attention_2
hardware_overrides:
  sm_100:
    impl: flash_attention_2
"""
    cfg = load_run_config_from_string(yaml_str, env={}, arch="sm_103")
    assert cfg["attention"]["impl"] == "flash_attention_2"


def test_hardware_overrides_noop_on_cpu():
    yaml_str = """
attention:
  impl: sdpa
hardware_overrides:
  sm_100:
    impl: flash_attention_2
"""
    cfg = load_run_config_from_string(yaml_str, env={}, arch=None)
    assert cfg["attention"]["impl"] == "sdpa"


# ----------------------------------------------------------------------------
# GATE_KEYS validation (defensive — keep them in train_v1.py, not YAML)
# ----------------------------------------------------------------------------


def test_validate_no_gate_keys_in_yaml_rejects_vocab_size():
    """vocab_size, hidden_size, etc. MUST come from king's HF config, not YAML.
    Allowing them in YAML would make Step 14c's gate-match assertion circular.
    """
    bad_yaml = "model:\n  vocab_size: 262144\n"
    with pytest.raises(ValueError, match="GATE_KEYS"):
        load_run_config_from_string(bad_yaml, env={}, arch=None)


def test_validate_no_gate_keys_in_yaml_rejects_model_type():
    bad_yaml = "model:\n  model_type: qwen3\n"
    with pytest.raises(ValueError, match="GATE_KEYS"):
        load_run_config_from_string(bad_yaml, env={}, arch=None)


def test_validate_no_gate_keys_unit():
    """Direct unit test on a synthetic dict with hidden_size."""
    with pytest.raises(ValueError, match="GATE_KEYS"):
        validate_no_gate_keys({"a": {"hidden_size": 4096}})
    # No gate keys → ok
    validate_no_gate_keys({"x": {"y": 1, "z": "ok"}})
