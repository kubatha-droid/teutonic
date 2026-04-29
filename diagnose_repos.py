#!/usr/bin/env python3
"""
Diagnose multiple HF repos on held-out shards and rank them by loss.

Purpose: decide which model to use as the warm-start for training. The best
warm-start is the one with the lowest held-out per-token loss on data similar
to what the validator evaluates on.

For each repo this reports:
  * download size (GB) vs. expected bf16 size — flags fp32 / untied storage
  * mean per-token loss on the eval shards
  * standard deviation (consistency)
  * top-1 token accuracy (another sanity signal)
  * inferred training state (random-init / lightly trained / well trained)

Results are sorted best-first. The first repo in the output is the one you
should probably use as --king-dir for train_king.py.

Usage:
    python diagnose_repos.py \
        --eval-shards-dir ~/teutonic/shards/diagnostic_only \
        --cache-dir ~/teutonic/repo_cache \
        --repos unconst/Teutonic-I \
                CargoHull/Teutonic-I-bin \
                dasLOL/Teutonic-I-8 \
                iotaminer/Teutonic-I-blitz-c1-m8 \
        --n-sequences 128 \
        --seq-len 2048

  * --cache-dir: where downloaded repos live. Re-runs skip already-downloaded.
  * --n-sequences: 64 × 2048 = 131K tokens per repo. Enough for loss stderr < 0.05.
    Bump to 256 if you want tighter intervals; the diagnostic is cheap either way.
  * --micro-batch default is 8 — reduce if you hit OOM on larger models.
"""

import argparse
import gc
import json
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

log = logging.getLogger("diagnose")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s: %(message)s")


# ---------------------------------------------------------------------------
# Shard I/O — .npy format (uint32 tokens, flat 1D array)
# ---------------------------------------------------------------------------

def load_shard_tokens(path):
    """Memmap a .npy shard. Returns 1D array of token IDs (uint32)."""
    return np.load(path, mmap_mode="r")


# ---------------------------------------------------------------------------
# Per-repo diagnosis
# ---------------------------------------------------------------------------

def diagnose_one(repo_id, cache_dir, eval_ids, seq_len, micro_batch, vocab):
    """Download, load, and score one repo. Returns a result dict."""
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoConfig

    repo_safe = repo_id.replace("/", "__")
    local_dir = Path(cache_dir) / repo_safe
    local_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    log.info("[%s] downloading (or reusing cache)...", repo_id)
    try:
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(local_dir),
            local_dir_use_symlinks=False,
            allow_patterns=["config.json", "*.safetensors",
                            "tokenizer*", "special_tokens_map.json",
                            "generation_config.json"],
        )
    except Exception as e:
        return {"repo": repo_id, "error": f"download failed: {type(e).__name__}: {e}"}

    # Measure on-disk size
    sft_files = list(local_dir.glob("*.safetensors"))
    if not sft_files:
        return {"repo": repo_id, "error": "no safetensors found"}
    disk_gb = sum(f.stat().st_size for f in sft_files) / 1e9

    # Load
    try:
        cfg = AutoConfig.from_pretrained(str(local_dir))
        if hasattr(cfg, "use_cache"):
            cfg.use_cache = False
        model = AutoModelForCausalLM.from_pretrained(
            str(local_dir), config=cfg, torch_dtype=torch.bfloat16,
        ).cuda().eval()
    except Exception as e:
        return {"repo": repo_id, "error": f"load failed: {type(e).__name__}: {e}"}

    n_params = sum(p.numel() for p in model.parameters())
    expected_bf16_gb = n_params * 2 / 1e9
    size_ratio = disk_gb / expected_bf16_gb

    # Score on the held-out batches
    all_losses = []
    top1_hits = 0
    total_toks = 0
    t_score = time.time()
    with torch.no_grad():
        for bs in range(0, eval_ids.size(0), micro_batch):
            batch = eval_ids[bs : bs + micro_batch].cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(batch).logits
            shift_logits = logits[:, :-1].contiguous()
            shift_labels = batch[:, 1:].contiguous()
            per_tok = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)).float(),
                shift_labels.view(-1),
                reduction="none",
            )
            all_losses.append(per_tok.cpu())
            preds = shift_logits.argmax(dim=-1)
            top1_hits += (preds == shift_labels).sum().item()
            total_toks += shift_labels.numel()
    scoring_time = time.time() - t_score

    losses_cat = torch.cat(all_losses)
    mean_loss = losses_cat.mean().item()
    std_loss = losses_cat.std().item()
    # Standard error of the per-sequence mean (conservative estimate)
    per_seq_mean = losses_cat.view(eval_ids.size(0), -1).mean(dim=1)
    stderr = per_seq_mean.std().item() / math.sqrt(per_seq_mean.numel())
    top1 = top1_hits / total_toks

    # Diagnosis
    expected_random = math.log(vocab)
    if mean_loss > expected_random - 0.3:
        state = "RANDOM-INIT"
    elif mean_loss > 8.0:
        state = "BARELY-TRAINED"
    elif mean_loss > 5.5:
        state = "LIGHTLY-PRETRAINED"
    elif mean_loss > 4.0:
        state = "MODERATELY-PRETRAINED"
    else:
        state = "WELL-PRETRAINED"

    # Cleanup
    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "repo": repo_id,
        "n_params_M": n_params / 1e6,
        "disk_gb": disk_gb,
        "expected_bf16_gb": expected_bf16_gb,
        "size_ratio": size_ratio,
        "mean_loss": mean_loss,
        "stderr": stderr,
        "std_loss": std_loss,
        "top1": top1,
        "state": state,
        "score_time_s": scoring_time,
        "total_time_s": time.time() - t0,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repos", nargs="+", required=True,
                   help="HF repo IDs to diagnose, e.g. unconst/Teutonic-I")
    p.add_argument("--eval-shards-dir", required=True)
    p.add_argument("--cache-dir", required=True,
                   help="Where to cache downloaded repos")
    p.add_argument("--n-sequences", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--eval-seed", type=int, default=42)
    p.add_argument("--output-json", default="diagnose_results.json")
    args = p.parse_args()

    assert torch.cuda.is_available(), "no CUDA device"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Build eval batch once from the first N sequences of the first eval shard.
    # All repos get scored on the exact same token sequences — apples-to-apples.
    eval_dir = Path(args.eval_shards_dir).expanduser()
    eval_shards = sorted(p_ for p_ in eval_dir.iterdir() if p_.is_file())
    assert eval_shards, f"no eval shards in {eval_dir}"
    log.info("loading tokens from %d eval shard(s)", len(eval_shards))

    # Pool tokens from all eval shards, sample N sequences deterministically
    pooled = []
    for sp in eval_shards:
        toks = load_shard_tokens(sp)
        n_seq = len(toks) // args.seq_len
        pooled.append((sp.name, toks, n_seq))

    total_seq = sum(n for _, _, n in pooled)
    assert total_seq >= args.n_sequences, (
        f"need {args.n_sequences} seqs, have {total_seq}"
    )

    rng = np.random.default_rng(args.eval_seed)
    flat_idx = rng.choice(total_seq, size=args.n_sequences, replace=False)
    # Map flat indices back to (shard, seq_within_shard)
    starts = np.cumsum([0] + [n for _, _, n in pooled])
    seq_arrays = []
    for f in flat_idx:
        si = int(np.searchsorted(starts, f, side="right") - 1)
        local = int(f - starts[si])
        toks = pooled[si][1]
        seq = toks[local * args.seq_len : (local + 1) * args.seq_len].astype(np.int64).copy()
        seq_arrays.append(seq)
    eval_ids = torch.from_numpy(np.stack(seq_arrays))
    log.info("prepared eval tensor: %s (%d tokens)",
             tuple(eval_ids.shape), eval_ids.numel())

    # Peek at vocab from the first repo's config (all should match)
    # We'll set this for real after the first repo loads. For now default
    # to the Gemma 3 value; the diagnose_one call re-reads config anyway.
    vocab = 262144

    results = []
    for repo in args.repos:
        log.info("=" * 60)
        log.info("DIAGNOSING: %s", repo)
        log.info("=" * 60)
        r = diagnose_one(
            repo, args.cache_dir, eval_ids,
            args.seq_len, args.micro_batch, vocab,
        )
        results.append(r)
        if "error" in r:
            log.error("[%s] %s", repo, r["error"])
            continue
        log.info(
            "[%s] loss=%.3f±%.3f top1=%.1f%% params=%.0fM disk=%.2fGB (ratio %.2fx) state=%s",
            repo, r["mean_loss"], r["stderr"], r["top1"] * 100,
            r["n_params_M"], r["disk_gb"], r["size_ratio"], r["state"],
        )

    # --- Ranking ---
    ok = [r for r in results if "error" not in r]
    ok.sort(key=lambda r: r["mean_loss"])
    print()
    print("=" * 78)
    print("  DIAGNOSIS RANKING (best warm-start first — lowest held-out loss)")
    print("=" * 78)
    fmt = "  {rank}. {repo:40s}  loss={loss:.3f}±{se:.3f}  top1={t1:5.1f}%  {state}"
    for i, r in enumerate(ok, 1):
        print(fmt.format(
            rank=i,
            repo=r["repo"],
            loss=r["mean_loss"],
            se=r["stderr"],
            t1=r["top1"] * 100,
            state=r["state"],
        ))

    # Size warnings
    weird_size = [r for r in ok if r["size_ratio"] > 1.5 or r["size_ratio"] < 0.8]
    if weird_size:
        print()
        print("  SIZE ANOMALIES (bf16 expected ~1.0x):")
        for r in weird_size:
            print(f"    - {r['repo']}: {r['disk_gb']:.2f} GB is {r['size_ratio']:.2f}x "
                  f"bf16 expected ({r['expected_bf16_gb']:.2f} GB) — likely fp32 or untied lm_head")

    # Errors
    errs = [r for r in results if "error" in r]
    if errs:
        print()
        print("  ERRORS:")
        for r in errs:
            print(f"    - {r['repo']}: {r['error']}")

    # Save JSON
    Path(args.output_json).write_text(json.dumps(results, indent=2))
    print()
    print(f"  results written to {args.output_json}")

    if ok:
        print()
        winner = ok[0]
        print(f"  RECOMMENDED --king-dir: ~/teutonic/repo_cache/"
              f"{winner['repo'].replace('/', '__')}")
        # Loss delta hint
        if len(ok) >= 2:
            delta = ok[1]["mean_loss"] - ok[0]["mean_loss"]
            if delta < 3 * ok[0]["stderr"]:
                print(f"  NOTE: winner is within noise of #2 (Δ={delta:+.3f}) — either is fine")
            else:
                print(f"  ({winner['repo']} beats #{ok[1]['repo']} by {delta:.3f} nats/tok)")


if __name__ == "__main__":
    main()
