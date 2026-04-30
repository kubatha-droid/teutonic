#!/usr/bin/env python3
"""Head-to-head LCB gate: a local challenger .safetensors vs the current
chain king (from dashboard). Thin wrapper around eval_torch.run_bootstrap_test.

King:       auto-fetched from dashboard; loaded from HF.
Challenger: loaded from a local .safetensors file; instantiated against the
            king's HF config so architecture/tokenizer match.

Prints VERDICT JSON to stdout. Exit 0 if LCB > delta (accepted), 1 if rejected.

IMPORTANT — training must be paused before running. Each model is ~6.58 GB bf16
(~15 GB both co-resident with activations). That fits on one B200 (180 GB),
but training currently holds ~175 GB per rank so the GPU must be freed first.

Usage:
    python eval_vs_king.py --challenger-path .../step_0006000.safetensors
                           [--king-repo <HF>] [--king-revision <SHA>]
                           [--eval-shard-id 472] [--n 100]
                           [--delta 0.01] [--alpha 0.001]
                           [--batch-size 16] [--seq-len 2048] [--gpu 0]

Validator defaults (must match for the LCB to be a meaningful gate):
    --delta 0.01 (validator accept threshold)
    --alpha 0.001 (one-sided LCB)
    --n-bootstrap 10000
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

log = logging.getLogger("eval_vs_king")


class LocalChallengerEvaluator:
    """Duck-types the MultiGPUEvaluator attributes needed by
    run_bootstrap_test / compute_paired_multi_gpu: gpu_ids (list),
    models (dict gpu_id -> model), devices (dict gpu_id -> 'cuda:N'),
    compute_losses(token_batches), shutdown()."""

    def __init__(self, model, gpu_id: int):
        self.gpu_ids = [gpu_id]
        self.models = {gpu_id: model}
        self.devices = {gpu_id: f"cuda:{gpu_id}"}

    def compute_losses(self, token_batches):
        from eval_torch import compute_batch_losses
        return compute_batch_losses(
            self.models[self.gpu_ids[0]],
            token_batches,
            self.devices[self.gpu_ids[0]],
        )

    def shutdown(self):
        pass


def load_challenger_from_local(path: str, config_from: str, device: str,
                               revision: str | None = None):
    """Instantiate a fresh model from king's config, load weights from local
    .safetensors, run a canary forward to surface attn-impl incompatibilities.

    Tries flash_attention_2 → sdpa → eager (same order as eval_torch and
    probe_check). `strict=False` accepts extra/missing keys (tied embeddings
    case in particular — our submissions strip lm_head.weight to match the
    king layout; the freshly-built model has lm_head as an aliased param,
    so load is fine either way)."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    from safetensors.torch import load_file

    token = os.environ.get("HF_TOKEN") or None
    cfg = AutoConfig.from_pretrained(config_from, token=token,
                                      revision=revision or None)
    # Our submission format ALWAYS strips lm_head.weight to match a tied
    # layout (submit_trained.py invariant). When the king's config has
    # tie_word_embeddings=False (e.g., iris-999), from_config would build an
    # untied model whose lm_head stays randomly initialised because the
    # submission file has no lm_head.weight -> challenger loss becomes
    # garbage. Force tie=True on the challenger build config regardless of
    # the king's setting so the missing lm_head re-ties to embed_tokens.
    last_exc: BaseException | None = None
    for attn_impl in ("flash_attention_2", "sdpa", "eager"):
        model = None
        try:
            cfg_copy = cfg.__class__.from_dict(cfg.to_dict())
            cfg_copy.attn_implementation = attn_impl
            cfg_copy.tie_word_embeddings = True
            model = AutoModelForCausalLM.from_config(
                cfg_copy, torch_dtype=torch.bfloat16,
            )
            sd = load_file(path, device="cpu")
            result = model.load_state_dict(sd, strict=False)
            if result.missing_keys:
                log.warning("challenger load: %d missing keys (sample: %s)",
                            len(result.missing_keys), result.missing_keys[:3])
            if result.unexpected_keys:
                log.warning("challenger load: %d unexpected keys (sample: %s)",
                            len(result.unexpected_keys), result.unexpected_keys[:3])
            model.to(device)
            model.eval()
            # Canary: one small forward to catch attn-impl incompatibilities
            # (e.g. FA2's head_dim=256 cap on Gemma-4).
            with torch.no_grad():
                inp = torch.randint(0, cfg.vocab_size, (1, 8), device=device)
                _ = model(inp)
            log.info("challenger loaded: %s via attn_implementation=%s (canary ok)",
                     path, attn_impl)
            return model
        except Exception as e:
            last_exc = e
            log.warning("challenger load attn=%s failed (%s); trying next",
                        attn_impl, e)
            if model is not None:
                try:
                    del model
                except Exception:
                    pass
            import torch as _t
            if _t.cuda.is_available():
                _t.cuda.empty_cache()
    raise RuntimeError(
        f"could not load {path} with any attention implementation"
    ) from last_exc


def resolve_eval_shard(args, eval_ids_config: str) -> str:
    """Turn a shard ID (int, from eval_shards.json) into a manifest shard key."""
    from shard_loader import fetch_manifest, _shard_id_from_key

    with open(os.path.expanduser(eval_ids_config)) as f:
        eval_cfg = json.load(f)
    eval_ids = eval_cfg.get("eval_shard_ids", [])

    if args.eval_shard_id is not None:
        target_id = args.eval_shard_id
        if target_id not in eval_ids:
            log.warning("shard %d not in eval_shard_ids=%s; using anyway",
                        target_id, eval_ids)
    else:
        if not eval_ids:
            raise RuntimeError(f"no eval_shard_ids in {eval_ids_config}")
        target_id = eval_ids[0]

    manifest = fetch_manifest()
    for s in manifest["shards"]:
        if _shard_id_from_key(s["key"]) == target_id:
            log.info("eval shard id=%d -> key=%s", target_id, s["key"])
            return s["key"]
    raise RuntimeError(f"shard id {target_id} not found in manifest")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--challenger-path", required=True,
                    help="Local .safetensors (typically "
                         "submissions/step_NNNNNNN.safetensors).")
    ap.add_argument("--king-repo", default=None,
                    help="HF repo for king. Default: auto from dashboard.")
    ap.add_argument("--king-revision", default=None,
                    help="King revision SHA. Default: dashboard's king_revision.")
    ap.add_argument("--skip-dashboard", action="store_true",
                    help="Don't query dashboard; require --king-repo.")
    ap.add_argument("--eval-shard-id", type=int, default=None,
                    help="Shard ID from eval_shards.json. Default: first listed.")
    ap.add_argument("--eval-shards-config",
                    default="~/teutonic/eval_shards.json",
                    help="Path to eval_shards.json")
    ap.add_argument("--n", type=int, default=20000,
                    help="Number of sequences to evaluate. Each is seq_len "
                         "tokens (default 2048). Validator uses 20000 — "
                         "anything smaller undersamples and variance "
                         "dominates, making local LCB results non-protective. "
                         "For a quick smoke test, pass --n 500 explicitly.")
    ap.add_argument("--delta", type=float, default=0.01,
                    help="LCB accept threshold. Validator: 0.01.")
    ap.add_argument("--alpha", type=float, default=0.001,
                    help="Bootstrap confidence level. Validator: 0.001.")
    ap.add_argument("--n-bootstrap", type=int, default=10000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--gpu", type=int, default=0,
                    help="GPU id; both models co-resident. ~15 GB total VRAM.")
    ap.add_argument("--seed", default="eval_vs_king:local",
                    help="Seed string for deterministic sequence selection.")
    # Step 15 stub: accept --config so callers can pass a single YAML
    # without breakage. Wiring (config-driven defaults) lands in Step 16.
    ap.add_argument("--config", default=None,
                    help="Path to run-config YAML. Stub-accepted for "
                         "uniformity; wiring lands in Step 16.")
    args = ap.parse_args()
    if args.config is not None:
        print(f"[eval_vs_king] --config supplied ({args.config}); "
              f"stub-accepted, legacy CLI flags remain in effect.",
              flush=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    # Resolve king from dashboard if not specified.
    dashboard_king = None
    if not args.skip_dashboard and args.king_repo is None:
        from submit_trained import fetch_dashboard_king
        dashboard_king = fetch_dashboard_king()
        if dashboard_king:
            args.king_repo = dashboard_king["hf_repo"]
            if args.king_revision is None:
                args.king_revision = dashboard_king.get("king_revision")
            log.info("dashboard: king=%s@%s reign=#%s crowned=%s king_hash=%s",
                     args.king_repo,
                     (args.king_revision or "HEAD")[:12],
                     dashboard_king.get("reign_number"),
                     dashboard_king.get("crowned_at", "?"),
                     (dashboard_king.get("king_hash") or "?")[:16])
    if args.king_repo is None:
        log.error("--king-repo required (dashboard unreachable or "
                  "--skip-dashboard set)")
        return 2

    sub_path = Path(args.challenger_path)
    if not sub_path.exists():
        log.error("challenger file missing: %s", sub_path)
        return 2

    for var in ("TEUTONIC_R2_ENDPOINT", "TEUTONIC_R2_ACCESS_KEY",
                "TEUTONIC_R2_SECRET_KEY"):
        if var not in os.environ:
            log.error("missing env var %s — source ~/env.sh first", var)
            return 2

    # Deferred import so --help is fast before torch / transformers set up.
    from eval_torch import R2, MultiGPUEvaluator, run_bootstrap_test

    log.info("=" * 60)
    log.info("EVAL VS KING — LOCAL CHALLENGER")
    log.info("  king:       %s@%s", args.king_repo,
             (args.king_revision or "HEAD")[:12])
    log.info("  challenger: %s (%.2f GB)",
             sub_path, sub_path.stat().st_size / 1e9)
    log.info("  GPU:        cuda:%d (both models co-resident)", args.gpu)
    log.info("  N=%d alpha=%s delta=%.4f bootstrap=%d batch=%d seq_len=%d",
             args.n, args.alpha, args.delta, args.n_bootstrap,
             args.batch_size, args.seq_len)

    r2 = R2()
    shard_key = resolve_eval_shard(args, args.eval_shards_config)
    log.info("  shard:      %s", shard_key)
    log.info("=" * 60)

    t0 = time.time()
    king_eval = MultiGPUEvaluator(
        args.king_repo, [args.gpu], label="king",
        revision=args.king_revision,
    )
    log.info("king loaded in %.1fs", time.time() - t0)

    t0 = time.time()
    challenger_model = load_challenger_from_local(
        str(sub_path), args.king_repo, f"cuda:{args.gpu}",
        revision=args.king_revision,
    )
    challenger_eval = LocalChallengerEvaluator(challenger_model, args.gpu)
    log.info("challenger loaded in %.1fs", time.time() - t0)

    verdict = run_bootstrap_test(
        king_eval, challenger_eval,
        r2, shard_key, args.n, args.alpha, args.delta,
        args.seq_len, args.batch_size, args.seed,
        n_bootstrap=args.n_bootstrap,
    )

    king_eval.shutdown()
    challenger_eval.shutdown()

    print()
    print("=" * 60)
    print("VERDICT")
    print("=" * 60)
    print(json.dumps(verdict, indent=2))
    print("=" * 60)
    if dashboard_king:
        print(f"king from dashboard: {args.king_repo} "
              f"reign #{dashboard_king.get('reign_number')}")
    print(f"challenger file:     {sub_path}")
    print(f"LCB={verdict['lcb']:.6f}  delta={verdict['delta']:.6f}  "
          f"accepted={verdict['accepted']}")
    print("=" * 60)

    return 0 if verdict["accepted"] else 1


if __name__ == "__main__":
    sys.exit(main())
