"""Run-config loader for Teutonic-VIII.

Single source of truth for hyperparameters lives at configs/run_template.yaml.
Per-key precedence:
    explicit CLI flag  >  YAML value  >  Python DEFAULTS in train_v1.py

For path templates that reference ${TEUTONIC_RUN_DIR}, the resolved value
follows its own precedence:
    --teutonic-run-dir CLI flag  >  $TEUTONIC_RUN_DIR env var
    >  yaml `run.teutonic_run_dir_default`  >  /persistent/teutonic_run

A stale env var must NEVER silently capture a run, so an explicit CLI flag
always wins. The order is enforced by `resolve_teutonic_run_dir`.

GATE_KEYS and ARCH_INVARIANTS deliberately stay as Python constants in
train_v1.py — moving them into YAML would make Step 14c's gate-match
assertion circular (asserting our config matches king's config when both
came from the same YAML pipeline defeats the gate's purpose).

Hardware overrides are applied at load time when a GPU arch is detected;
on CPU-only boxes they are a no-op (the training script itself will surface
the CPU-mode warnings).
"""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any, Optional

import yaml

log = logging.getLogger(__name__)


_TEUTONIC_RUN_DIR_FALLBACK = "/persistent/teutonic_run"

# Keys whose values must never be flipped to False by any config-merge
# path. Submission pipeline (submit_trained.normalize_staged_tie_embedding)
# already forces tie=True at upload time; this is a defensive belt-and-
# suspenders layer at the YAML boundary.
_NEVER_FALSE_KEYS: tuple[str, ...] = (
    "tie_word_embeddings",
)


# ----------------------------------------------------------------------------
# TEUTONIC_RUN_DIR resolution (CLI > env > YAML default > fallback)
# ----------------------------------------------------------------------------

def resolve_teutonic_run_dir(
    cli_value: Optional[str] = None,
    env_var: Optional[str] = None,
    yaml_default: Optional[str] = None,
    *,
    fallback: str = _TEUTONIC_RUN_DIR_FALLBACK,
) -> str:
    """Resolve TEUTONIC_RUN_DIR with strict precedence.

    Precedence (first non-None wins):
      1. cli_value     — explicit --teutonic-run-dir flag
      2. env_var       — $TEUTONIC_RUN_DIR (typically passed in by caller
                         after reading os.environ)
      3. yaml_default  — `run.teutonic_run_dir_default` from the loaded YAML
      4. fallback      — `/persistent/teutonic_run`

    A stale env var must NOT silently capture a run that was launched with
    an explicit CLI flag. That's why CLI > env. Conversely, env > YAML so
    that an operator can override a checked-in YAML default for a given
    machine without editing the file.
    """
    if cli_value:
        return cli_value
    if env_var:
        return env_var
    if yaml_default:
        return yaml_default
    return fallback


# ----------------------------------------------------------------------------
# ${VAR} expansion in YAML string values
# ----------------------------------------------------------------------------

# Matches ${VAR} only — does NOT match $VAR (we want explicit braces).
_ENV_VAR_PATTERN = re.compile(r"\$\{([A-Z_][A-Z0-9_]*)\}")


def expand_vars(value: Any, mapping: dict[str, str]) -> Any:
    """Recursively expand ${VAR} references in strings using `mapping`.

    Non-string leaves pass through unchanged. Unknown ${VAR} references
    are left in place (string-substituted to empty would be a silent bug;
    leaving the literal lets the consuming code fail loudly). The caller
    can pre-validate or post-validate as needed.
    """
    if isinstance(value, str):
        def _sub(m):
            name = m.group(1)
            return mapping.get(name, m.group(0))  # leave literal if missing
        return _ENV_VAR_PATTERN.sub(_sub, value)
    if isinstance(value, dict):
        return {k: expand_vars(v, mapping) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_vars(v, mapping) for v in value]
    return value


# ----------------------------------------------------------------------------
# GPU arch detection
# ----------------------------------------------------------------------------

def detect_gpu_arch() -> Optional[str]:
    """Return 'sm_<XX>' for the local GPU, or None if no GPU is visible.

    On CPU-only boxes (the prep box), returns None and the caller skips
    hardware overrides entirely.
    """
    try:
        import torch  # local import — config_loader should be usable in tests
        if not torch.cuda.is_available():
            return None
        major, minor = torch.cuda.get_device_capability(0)
        return f"sm_{major}{minor}"
    except Exception as e:
        log.warning("detect_gpu_arch failed (%s); assuming CPU", e)
        return None


# ----------------------------------------------------------------------------
# Hardware overrides merge
# ----------------------------------------------------------------------------

def apply_hardware_overrides(cfg: dict, arch: Optional[str]) -> dict:
    """Merge `hardware_overrides[<arch>]` into the relevant top-level
    sections (currently `attention`).

    No-op when arch is None (CPU mode) or when the YAML has no entry for
    the detected arch (deliberately empty — the runtime sanity check
    decides). Returns a new dict; does not mutate the input.
    """
    if arch is None:
        return cfg
    overrides = (cfg.get("hardware_overrides") or {}).get(arch)
    if not overrides:
        return cfg
    out = {**cfg}
    out["attention"] = {**(cfg.get("attention") or {}), **overrides}
    return out


# ----------------------------------------------------------------------------
# Defensive validation — catch known-bad YAML shapes BEFORE training starts
# ----------------------------------------------------------------------------

def _walk_dicts(value: Any, path: str = ""):
    """Yield (key_path, value) pairs for every leaf inside nested dicts."""
    if isinstance(value, dict):
        for k, v in value.items():
            yield from _walk_dicts(v, f"{path}.{k}" if path else k)
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from _walk_dicts(v, f"{path}[{i}]")
    else:
        yield path, value


def validate_no_tie_flip(cfg: dict) -> None:
    """Refuse any YAML that tries to set tie_word_embeddings=False at any
    nesting level.

    Raison d'être: the submission pipeline forces tie=True at upload time
    via submit_trained.normalize_staged_tie_embedding, and the validator
    will reject anything that loads a random lm_head. A YAML that flips
    tie=False would be a silent footgun if the upload-time normalize
    were ever bypassed (e.g., a future driver path that uploads a raw
    checkpoint). Refuse loudly at config-load time — defense in depth.
    """
    for path, val in _walk_dicts(cfg):
        last_key = path.rsplit(".", 1)[-1].split("[")[0]
        if last_key in _NEVER_FALSE_KEYS and val is False:
            raise ValueError(
                f"config refuses to set {last_key} to False at {path!r}; "
                f"submission pipeline requires tied embeddings (see "
                f"submit_trained.normalize_staged_tie_embedding). If you "
                f"genuinely need an untied submission, this guard must be "
                f"removed deliberately, not bypassed by YAML."
            )


def validate_no_gate_keys(cfg: dict) -> None:
    """Refuse any YAML that tries to set validator GATE_KEYS values.

    GATE_KEYS (vocab_size, hidden_size, num_hidden_layers, ...) are
    properties of the king's HF config — they MUST come from
    AutoConfig.from_pretrained(king_dir), not from our YAML. Allowing
    them in YAML would make Step 14c's assert_validator_gate_match
    circular (asserting our config matches king's config when both came
    from the same source). See GATE_KEYS in train_v1.py.
    """
    GATE_KEYS = (
        "vocab_size", "hidden_size", "num_hidden_layers",
        "num_attention_heads", "num_key_value_heads", "head_dim",
        "intermediate_size", "model_type",
    )
    offenders = []
    for path, _val in _walk_dicts(cfg):
        last_key = path.rsplit(".", 1)[-1].split("[")[0]
        if last_key in GATE_KEYS:
            offenders.append(path)
    if offenders:
        raise ValueError(
            f"config contains validator GATE_KEYS at {offenders!r}; "
            f"these must come from king HF config, not YAML "
            f"(see Step 14c assert_validator_gate_match)."
        )


# ----------------------------------------------------------------------------
# Top-level loader
# ----------------------------------------------------------------------------

def load_run_config_from_string(
    yaml_str: str,
    *,
    cli_run_dir: Optional[str] = None,
    env: Optional[dict] = None,
    arch: Optional[str] = "_DETECT",
) -> dict:
    """Parse YAML and apply: var expansion, hardware overrides, validation.

    Args:
        yaml_str: raw YAML text.
        cli_run_dir: --teutonic-run-dir CLI flag value, or None.
        env: dict of env vars (defaults to os.environ); pass an explicit
            dict for tests so we don't depend on shell state.
        arch: 'sm_100' / 'sm_90' / ... / None / '_DETECT'. The default
            '_DETECT' calls detect_gpu_arch() on the local box. Pass an
            explicit value (including None for CPU mode) in tests.

    Returns the resolved config dict. Raises ValueError on
    tie_word_embeddings=False or GATE_KEYS in YAML.
    """
    if env is None:
        env = dict(os.environ)
    raw = yaml.safe_load(yaml_str) or {}

    # Resolve TEUTONIC_RUN_DIR with strict precedence (CLI > env > YAML > fallback).
    yaml_default = (raw.get("run") or {}).get("teutonic_run_dir_default")
    run_dir = resolve_teutonic_run_dir(
        cli_value=cli_run_dir,
        env_var=env.get("TEUTONIC_RUN_DIR"),
        yaml_default=yaml_default,
    )

    # Build a substitution mapping. Pass through any extra env vars that
    # appear in the YAML (e.g. R2_ACCOUNT_ID for the durability section).
    mapping = dict(env)
    mapping["TEUTONIC_RUN_DIR"] = run_dir

    expanded = expand_vars(raw, mapping)

    # Hardware overrides — None on CPU; '_DETECT' triggers detection.
    if arch == "_DETECT":
        arch = detect_gpu_arch()
    cfg = apply_hardware_overrides(expanded, arch)

    # Validation gates. These fire BEFORE any caller can act on the config.
    validate_no_tie_flip(cfg)
    validate_no_gate_keys(cfg)

    # Pin the resolved run_dir so callers don't have to re-derive it.
    cfg["_resolved_teutonic_run_dir"] = run_dir
    cfg["_resolved_arch"] = arch
    return cfg


def load_run_config(
    path: str | Path,
    *,
    cli_run_dir: Optional[str] = None,
    env: Optional[dict] = None,
    arch: Optional[str] = "_DETECT",
) -> dict:
    """File-backed wrapper around `load_run_config_from_string`."""
    p = Path(path)
    return load_run_config_from_string(
        p.read_text(),
        cli_run_dir=cli_run_dir,
        env=env,
        arch=arch,
    )
