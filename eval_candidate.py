#!/usr/bin/env python3
"""Operator-driven candidate evaluation for Teutonic-VIII (Run 1).

Standalone CLI: takes a submission checkpoint (one of the .safetensors
files produced by save_submission_checkpoint) and runs validator-math-
correct paired bootstrap LCB against the current king. Prints a SUBMIT /
MARGINAL / DEFER recommendation.

Use this BEFORE registering a fresh hotkey + paying the chain commit
fee. If LCB >= 0.015 (our buffer above validator's 0.01 threshold), the
candidate is worth submitting.

Usage:
    python eval_candidate.py \\
        --candidate-ckpt /persistent/teutonic_run/main_run_50b/submissions/step_0001694.safetensors \\
        --king-repo iris-999/Teutonic-VIII-5GCPdbk3-v23x_r5s150_70-01

Validator seed-match: if --block-hash and --hotkey are provided, seed_str
is set to "{block_hash}:{hotkey}" matching the validator's online eval
exactly. Without these (preflight mode), uses a deterministic seed
derived from candidate path + king repo, which gives a representative
mu_hat / LCB estimate on a different shard than the validator will
sample. Run multiple preflight evals (with different --preflight-tag
values) to bound the variance.

Validator-math invariants replicated here (citations: eval_torch.py):
    Window length:     2048 (locked SEQ_LEN, validator.py:44)
    Sample count:      10000 (locked EVAL_N, validator.py:41)
    Sampling:          blake2b(seed_str, 8) -> PCG64 -> choice(N, no replace)
    BOS handling:      none (no prepend; eval_torch.py:438-475)
    Softmax precision: bf16 (no fp32 upcast; eval_torch.py:422,464,468)
    LCB formula:       bootstrap percentile, seed^0xB007, alpha-quantile
                       (eval_torch.py:1163-1170)

Inert isolation:
  - Does NOT import train_v1.
  - Does NOT mutate global state.
  - Reads only: candidate ckpt, king repo, eval_shards.json, R2 manifest.
"""
from __future__ import annotations
import argparse
import json
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Optional

log = logging.getLogger("eval_candidate")


# Locked thresholds (BRANCH_STATE.md §2 + validator.py:41-42).
LOCKED_EVAL_N: int = 10_000
LOCKED_SEQ_LEN: int = 2048
LOCKED_ALPHA: float = 0.001
VALIDATOR_DELTA: float = 0.01     # validator's online cutoff
SUBMIT_THRESHOLD: float = 0.015   # our buffer above validator's 0.01
MARGINAL_THRESHOLD: float = 0.012 # below this = DEFER


# ---------------------------------------------------------------------------
# Seed construction (matches validator/eval_server logic)
# ---------------------------------------------------------------------------

def build_seed_str(
    *,
    block_hash: Optional[str],
    hotkey: Optional[str],
    candidate_path: Path,
    king_repo: str,
    preflight_tag: str = "preflight",
) -> tuple[str, str]:
    """Return (seed_str, mode).

    mode="validator_match"  if block_hash + hotkey both provided. The seed
                             matches what validator/eval_server uses post-
                             reveal byte-for-byte (eval_server.py:407
                             seed_str = f"{block_hash}:{hotkey}").
    mode="preflight"        otherwise. Deterministic seed derived from
                             (preflight_tag, candidate basename, king_repo).
                             Different shard/window pick than validator
                             will use; mu_hat/LCB are representative not
                             byte-for-byte.
    """
    if block_hash and hotkey:
        return f"{block_hash}:{hotkey}", "validator_match"
    cand_basename = Path(candidate_path).name
    return f"{preflight_tag}:{cand_basename}:{king_repo}", "preflight"


# ---------------------------------------------------------------------------
# Candidate staging — turn a bare .safetensors into a HF-loadable dir
# ---------------------------------------------------------------------------

def stage_candidate_for_eval(
    candidate_ckpt: Path, king_repo: str, stage_root: Path,
) -> Path:
    """Build a directory layout that AutoModelForCausalLM.from_pretrained
    accepts. save_submission_checkpoint produces only the weights file
    (model.safetensors-equivalent named step_NNNNNNN.safetensors); we
    copy the king's config.json (architecture is identical per GATE_KEYS)
    and rename the weights file to model.safetensors.
    """
    candidate_ckpt = Path(candidate_ckpt)
    if not candidate_ckpt.exists():
        raise FileNotFoundError(f"candidate ckpt not found: {candidate_ckpt}")
    if candidate_ckpt.is_dir():
        # Already a HF-loadable dir; pass through.
        return candidate_ckpt

    stage_dir = Path(stage_root) / candidate_ckpt.stem
    stage_dir.mkdir(parents=True, exist_ok=True)

    # Copy weights as model.safetensors.
    target_weights = stage_dir / "model.safetensors"
    if not target_weights.exists():
        log.info("staging candidate weights -> %s", target_weights)
        # symlink to avoid duplicating ~16 GB; fall back to copy if
        # symlinks not supported.
        try:
            target_weights.symlink_to(candidate_ckpt.resolve())
        except (OSError, NotImplementedError):
            shutil.copy2(candidate_ckpt, target_weights)

    # Pull king's config.json (cheap, cached).
    target_config = stage_dir / "config.json"
    if not target_config.exists():
        from huggingface_hub import hf_hub_download
        king_cfg = hf_hub_download(king_repo, "config.json")
        # Strip leaky keys before writing (we do this on our submissions
        # via submit_trained.py; do it here too so the staged candidate
        # config is clean).
        leaky = {
            "_name_or_path", "_commit_hash", "_attn_implementation_internal",
            "transformers_version", "auto_map", "_diffusers_version",
            "_pipeline_tag",
        }
        with open(king_cfg) as f:
            cfg = json.load(f)
        for k in list(cfg.keys()):
            if k in leaky:
                cfg.pop(k)
        target_config.write_text(json.dumps(cfg, indent=2))

    return stage_dir


# ---------------------------------------------------------------------------
# Recommendation logic
# ---------------------------------------------------------------------------

def recommendation(lcb: float) -> str:
    if lcb >= SUBMIT_THRESHOLD:
        return "SUBMIT"
    if lcb >= MARGINAL_THRESHOLD:
        return "MARGINAL"
    return "DEFER"


def format_verdict(
    *,
    candidate_path: Path,
    king_repo: str,
    seed_str: str,
    seed_mode: str,
    mu_hat: float,
    lcb: float,
    n_samples: int,
) -> str:
    rec = recommendation(lcb)
    lines = [
        "=" * 70,
        "TEUTONIC-VIII CANDIDATE EVAL VERDICT",
        "=" * 70,
        f"  Candidate ckpt:    {candidate_path}",
        f"  King repo:         {king_repo}",
        f"  Seed mode:         {seed_mode}",
        f"  Seed str:          {seed_str}",
        f"  Windows:           {n_samples}  (locked validator EVAL_N=10000)",
        f"  alpha:             {LOCKED_ALPHA}",
        f"  mu_hat:            {mu_hat:+.4f}  nats/token (king - challenger)",
        f"  LCB at alpha:      {lcb:+.4f}  nats/token",
        f"  Validator cutoff:  {VALIDATOR_DELTA}  (our buffer: {SUBMIT_THRESHOLD})",
        "",
        f"  RECOMMENDATION:    {rec}",
        "",
    ]
    if rec == "SUBMIT":
        lines.append("  LCB clears our 0.015 buffer above validator's 0.01 threshold.")
        lines.append("  Candidate is submission-ready: register hotkey + invoke")
        lines.append("  submit_trained.py.")
    elif rec == "MARGINAL":
        lines.append("  LCB is in the 0.010-0.015 band: above validator's threshold")
        lines.append("  but inside our buffer. Risk of validator-side LCB falling")
        lines.append("  below 0.010 due to seed-vs-shard divergence.")
        if seed_mode == "preflight":
            lines.append("  Recommendation: re-run after chain-commit reveal with")
            lines.append("  --block-hash + --hotkey for byte-for-byte validator match.")
        else:
            lines.append("  Recommendation: SUBMIT only if you're comfortable burning")
            lines.append("  the hotkey on a borderline result.")
    else:  # DEFER
        lines.append("  LCB below MARGINAL band. Candidate would not survive")
        lines.append("  validator's 0.01 threshold. Wait for next submission ckpt.")
    lines.append("=" * 70)
    if seed_mode == "preflight":
        lines.append("  NOTE: preflight seed -- different shard/windows than the")
        lines.append("  validator will sample post-reveal. mu_hat/LCB are")
        lines.append("  representative estimates, not byte-for-byte.")
        lines.append("=" * 70)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Held-out shard selection (mirrors validator.py:1957)
# ---------------------------------------------------------------------------

def select_held_out_shard(
    seed_str: str,
    eval_shards_config: Path,
    manifest: dict,
) -> str:
    """Per validator.py:1957: shard_idx = blake2b(seed) % n_shards.
    But validator picks from ALL shards; we want a HELD-OUT shard. So
    we restrict to the eval_shards.json exclusion list, then take
    blake2b(seed) % n_held_out.

    This is intentionally NOT identical to validator's shard selection
    (validator picks from ALL shards because it has access to the entire
    corpus; we hold OUT specific shards from training and only those are
    safe to eval against). Operator should treat the result as
    representative not byte-for-byte (already disclaimed in seed-mode
    preflight).
    """
    import hashlib
    with open(eval_shards_config) as f:
        cfg = json.load(f)
    held_out_ids = sorted(set(cfg.get("eval_shard_ids", [])) |
                          set(cfg.get("diagnostic_shard_ids", [])))
    if not held_out_ids:
        raise RuntimeError(
            f"eval_shards_config {eval_shards_config} has no held-out shard IDs"
        )

    # Map held-out IDs to manifest shard keys.
    from shard_loader import _shard_id_from_key
    id_to_key = {_shard_id_from_key(s["key"]): s["key"] for s in manifest["shards"]}
    held_out_keys = [id_to_key[sid] for sid in held_out_ids if sid in id_to_key]
    if not held_out_keys:
        raise RuntimeError(
            "no held-out shard IDs are present in the manifest"
        )

    seed = int.from_bytes(
        hashlib.blake2b(seed_str.encode(), digest_size=8).digest(),
        "little",
    )
    pick = held_out_keys[seed % len(held_out_keys)]
    log.info("selected held-out shard %s (from %d candidates, seed=%d)",
             pick, len(held_out_keys), seed)
    return pick


# ---------------------------------------------------------------------------
# Main flow
# ---------------------------------------------------------------------------

def run_candidate_eval(
    *,
    candidate_ckpt: Path,
    king_repo: str,
    eval_shards_config: Path,
    num_windows: int,
    num_gpus: Optional[int],
    block_hash: Optional[str],
    hotkey: Optional[str],
    preflight_tag: str,
    stage_root: Path,
    # Test injection points:
    eval_runner=None,                # None -> use eval_torch.run_bootstrap_test
    manifest_loader=None,             # None -> use shard_loader.fetch_manifest
) -> dict:
    """Returns a verdict dict: candidate, king, seed_*, mu_hat, lcb, n,
    recommendation. Tests inject mock eval_runner / manifest_loader to
    avoid GPU + network."""
    seed_str, seed_mode = build_seed_str(
        block_hash=block_hash, hotkey=hotkey,
        candidate_path=candidate_ckpt, king_repo=king_repo,
        preflight_tag=preflight_tag,
    )
    log.info("seed_str=%s mode=%s", seed_str, seed_mode)

    # Stage candidate as HF-loadable dir.
    stage_dir = stage_candidate_for_eval(candidate_ckpt, king_repo, stage_root)
    log.info("staged candidate at %s", stage_dir)

    # Pick held-out shard.
    if manifest_loader is None:
        from shard_loader import fetch_manifest
        manifest = fetch_manifest()
    else:
        manifest = manifest_loader()
    shard_key = select_held_out_shard(seed_str, eval_shards_config, manifest)

    # Run paired-eval. eval_runner shape: callable returning a dict with
    # 'mu_hat', 'lcb', 'n_samples'. Default uses eval_torch.run_bootstrap_test.
    if eval_runner is None:
        eval_runner = _default_eval_runner
    result = eval_runner(
        king_repo=king_repo,
        challenger_path=str(stage_dir),
        shard_key=shard_key,
        seed_str=seed_str,
        num_windows=num_windows,
        num_gpus=num_gpus,
    )

    return {
        "candidate_ckpt": str(candidate_ckpt),
        "king_repo": king_repo,
        "seed_str": seed_str,
        "seed_mode": seed_mode,
        "shard_key": shard_key,
        "mu_hat": result["mu_hat"],
        "lcb": result["lcb"],
        "n_samples": result["n_samples"],
        "recommendation": recommendation(result["lcb"]),
    }


def _default_eval_runner(
    *, king_repo, challenger_path, shard_key, seed_str, num_windows, num_gpus,
) -> dict:
    """Production path: invoke eval_torch's MultiGPUEvaluator + run_bootstrap_test."""
    import torch
    from eval_torch import (
        R2, MultiGPUEvaluator, parse_gpu_ids, run_bootstrap_test,
    )

    if num_gpus is None:
        num_gpus = torch.cuda.device_count()
    if num_gpus < 2:
        raise RuntimeError(
            f"need at least 2 GPUs for paired eval; found {num_gpus}"
        )
    gpu_ids = list(range(num_gpus))
    mid = len(gpu_ids) // 2
    king_gpus = gpu_ids[:mid]
    chall_gpus = gpu_ids[mid:]
    log.info("king GPUs: %s  challenger GPUs: %s", king_gpus, chall_gpus)

    king_eval = MultiGPUEvaluator(king_repo, king_gpus, label="king")
    challenger_eval = MultiGPUEvaluator(
        challenger_path, chall_gpus, label="challenger",
    )

    r2 = R2()
    verdict = run_bootstrap_test(
        king_eval, challenger_eval, r2, shard_key,
        eval_n=num_windows, alpha=LOCKED_ALPHA, delta=VALIDATOR_DELTA,
        seq_len=LOCKED_SEQ_LEN, batch_size=64, seed_str=seed_str,
        n_bootstrap=10_000,
    )
    # run_bootstrap_test returns {accept, mu_hat, lcb, ...}
    return {
        "mu_hat": float(verdict["mu_hat"]),
        "lcb": float(verdict["lcb"]),
        "n_samples": int(verdict.get("n_samples", num_windows)),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    p = argparse.ArgumentParser(
        description="Operator candidate eval (validator-math-correct).",
    )
    p.add_argument("--candidate-ckpt", required=True,
                   help="Path to submission .safetensors (or HF-loadable dir)")
    p.add_argument("--king-repo", required=True,
                   help="HF repo of current king (e.g. iris-999/Teutonic-VIII-...)")
    p.add_argument("--eval-shards-config",
                   default=os.path.expanduser("~/teutonic/eval_shards.json"),
                   help="Path to eval_shards.json with held-out shard IDs")
    p.add_argument("--num-windows", type=int, default=LOCKED_EVAL_N,
                   help=f"Eval window count (default: {LOCKED_EVAL_N} = locked validator EVAL_N)")
    p.add_argument("--num-gpus", type=int, default=None,
                   help="Number of GPUs (default: detect via torch.cuda.device_count)")
    p.add_argument("--block-hash", default=None,
                   help="Chain block hash at reveal time (for validator-match seed)")
    p.add_argument("--hotkey", default=None,
                   help="Submitting hotkey ss58 (for validator-match seed)")
    p.add_argument("--preflight-tag", default="preflight",
                   help="Tag prefix for preflight seed (rotate to bound variance)")
    p.add_argument("--stage-root", default="/tmp/teutonic_eval_stage",
                   help="Where to stage the HF-loadable candidate dir")
    args = p.parse_args(argv)

    verdict = run_candidate_eval(
        candidate_ckpt=Path(args.candidate_ckpt),
        king_repo=args.king_repo,
        eval_shards_config=Path(args.eval_shards_config),
        num_windows=args.num_windows,
        num_gpus=args.num_gpus,
        block_hash=args.block_hash,
        hotkey=args.hotkey,
        preflight_tag=args.preflight_tag,
        stage_root=Path(args.stage_root),
    )

    print(format_verdict(
        candidate_path=Path(args.candidate_ckpt),
        king_repo=args.king_repo,
        seed_str=verdict["seed_str"],
        seed_mode=verdict["seed_mode"],
        mu_hat=verdict["mu_hat"],
        lcb=verdict["lcb"],
        n_samples=verdict["n_samples"],
    ))

    # Exit 0 = SUBMIT, 1 = MARGINAL, 2 = DEFER. Useful for shell scripts.
    return {"SUBMIT": 0, "MARGINAL": 1, "DEFER": 2}[verdict["recommendation"]]


if __name__ == "__main__":
    sys.exit(main())
