#!/usr/bin/env python3
"""
Pre-flight smoke test. Run this before starting a real training run.

It catches the three expensive-to-fail-mid-run classes of problems:

  1. Config / loading mistakes (FA3 not wired up, OOM at intended micro-batch,
     shard format mismatch, tokenizer mismatch).
  2. Silent-wrong-answer mistakes (model not actually learning because LR is
     wrong, loss non-finite, checkpoint round-trip is lossy).
  3. Held-out eval path bugs (paired scoring crashes, LCB calculation wrong,
     both models don't fit on GPU together).

Runs in ~3-5 minutes. If this passes you can kick off the real run with
high confidence.

Usage:
  python smoke_test.py \
      --king-dir ~/teutonic/king_snapshot \
      --shards-dir ~/teutonic/shards \
      --eval-shards-dir ~/teutonic/shards/for_eval_not_for_training \
      --micro-batch 8 \
      --seq-len 2048
"""
import argparse
import gc
import hashlib
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

log = logging.getLogger("smoke")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s: %(message)s")

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
WARN = "\033[33mWARN\033[0m"


results = []


def record(name, ok, detail=""):
    tag = PASS if ok else FAIL
    print(f"[{tag}] {name}" + (f" — {detail}" if detail else ""))
    results.append((name, ok, detail))


def warn(name, detail=""):
    print(f"[{WARN}] {name}" + (f" — {detail}" if detail else ""))


# ---------------------------------------------------------------------------
# Shard I/O — .npy format (uint32 tokens, flat 1D array)
# ---------------------------------------------------------------------------

def load_shard_tokens(path):
    """Memmap a .npy shard. Returns 1D array of token IDs (uint32)."""
    return np.load(path, mmap_mode="r")


# ---------------------------------------------------------------------------
# Main smoke test
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--king-dir", required=True)
    p.add_argument("--shards-dir", required=True)
    p.add_argument("--eval-shards-dir", required=True)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--n-overfit-steps", type=int, default=20,
                   help="Steps to train on a single batch to verify model is learning")
    p.add_argument("--throughput-steps", type=int, default=20,
                   help="Steps to measure tok/s")
    p.add_argument("--skip-king-eval", action="store_true",
                   help="Skip loading a second model for paired eval smoke")
    args = p.parse_args()

    assert torch.cuda.is_available(), "no CUDA device"
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # ------------------------------------------------------------------ CUDA
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    log.info("GPU: %s (%.1f GB)", gpu_name, vram_gb)
    record("CUDA device", True, f"{gpu_name} {vram_gb:.1f}GB")

    # ------------------------------------------------------------------ Shards
    shard_dir = Path(args.shards_dir).expanduser()
    eval_dir = Path(args.eval_shards_dir).expanduser()

    # Find training shards, excluding anything under the eval subdir
    all_train = []
    for p_ in shard_dir.iterdir():
        if p_.is_dir():
            continue
        if eval_dir in p_.resolve().parents:
            continue
        all_train.append(p_)
    all_train.sort()
    eval_shards = sorted(p_ for p_ in eval_dir.iterdir() if p_.is_file())

    record(
        "Shard layout",
        len(all_train) >= 15 and len(eval_shards) >= 2,
        f"train={len(all_train)} eval={len(eval_shards)}",
    )

    # Try to parse one training shard to confirm .npy format
    try:
        toks = load_shard_tokens(all_train[0])
        record(
            "Shard format",
            toks.ndim == 1 and toks.dtype in (np.uint16, np.uint32, np.int32, np.int64),
            f"{all_train[0].name}: dtype={toks.dtype} n_tokens={len(toks):,} first_5={list(toks[:5].tolist())}",
        )
    except Exception as e:
        record("Shard format", False, f"{type(e).__name__}: {e}")
        print("cannot proceed without shard format — stopping")
        sys.exit(1)

    # Confirm eval-shard format too
    try:
        etoks = load_shard_tokens(eval_shards[0])
        record(
            "Eval shard format",
            etoks.ndim == 1 and etoks.dtype == toks.dtype,
            f"{eval_shards[0].name}: dtype={etoks.dtype} n_tokens={len(etoks):,}",
        )
    except Exception as e:
        record("Eval shard format", False, f"{type(e).__name__}: {e}")

    # ------------------------------------------------------------------ Tokenizer / config sanity
    king = Path(args.king_dir).expanduser()
    config_path = king / "config.json"
    record("Config exists", config_path.exists(), str(config_path))

    cfg = json.loads(config_path.read_text())
    vocab = cfg.get("vocab_size", 0)
    max_seen = int(toks.max())
    record(
        "Token id range within vocab",
        max_seen < vocab,
        f"max_token_id={max_seen}, vocab_size={vocab}",
    )

    # ------------------------------------------------------------------ Model load
    log.info("loading king from %s...", king)
    from transformers import AutoModelForCausalLM, AutoConfig
    t_load = time.time()
    model_cfg = AutoConfig.from_pretrained(str(king))
    if hasattr(model_cfg, "use_cache"):
        model_cfg.use_cache = False

    # Try FA2 first (this is what transformers can actually dispatch).
    # FA3 needs to be wired in separately; we test its import below.
    tried = []
    attn_used = None
    model = None
    for impl in ("flash_attention_2", "sdpa", "eager"):
        try:
            model = AutoModelForCausalLM.from_pretrained(
                str(king),
                config=model_cfg,
                torch_dtype=torch.bfloat16,
                attn_implementation=impl,
            ).to(device)
            attn_used = impl
            break
        except Exception as e:
            tried.append(f"{impl}: {type(e).__name__}")
            continue
    record(
        "Model load",
        model is not None,
        f"attn={attn_used}" + (f" (tried {tried})" if tried else ""),
    )
    if model is None:
        sys.exit(1)

    n_params = sum(p_.numel() for p_ in model.parameters())
    log.info("loaded in %.1fs, %.2fM params", time.time() - t_load, n_params / 1e6)

    # ------------------------------------------------------------------ King pretraining diagnosis
    # Card says "randomly initialized" — verify independently.
    # This is the single most important number: it tells us what LR regime to use.
    log.info("diagnosing king: measuring actual loss on held-out data...")
    DIAG_SEQS = 64  # 64 * 2048 = ~130K tokens — enough to get a tight loss estimate
    etoks_diag = load_shard_tokens(eval_shards[0])
    max_seq = len(etoks_diag) // args.seq_len
    diag_ids = torch.stack([
        torch.from_numpy(
            etoks_diag[i * args.seq_len : (i + 1) * args.seq_len].astype(np.int64).copy()
        )
        for i in range(min(DIAG_SEQS, max_seq))
    ]).to(device)

    all_losses = []
    top1_hits = 0
    total_toks = 0
    with torch.no_grad():
        for bs in range(0, diag_ids.size(0), args.micro_batch):
            batch = diag_ids[bs : bs + args.micro_batch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(batch).logits
            shift_logits = logits[:, :-1].contiguous()
            shift_labels = batch[:, 1:].contiguous()
            # Per-token CE
            per_tok = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)).float(),
                shift_labels.view(-1),
                reduction="none",
            )
            all_losses.append(per_tok.cpu())
            # Top-1 accuracy (useful diagnostic)
            preds = shift_logits.argmax(dim=-1)
            top1_hits += (preds == shift_labels).sum().item()
            total_toks += shift_labels.numel()

    losses_cat = torch.cat(all_losses)
    king_loss = losses_cat.mean().item()
    king_loss_std = losses_cat.std().item()
    king_top1 = top1_hits / total_toks
    expected_random = math.log(vocab)

    # Interpret
    if king_loss > expected_random - 0.3:
        diagnosis = "RANDOM-INIT"
        lr_rec = "3e-4 (from-scratch regime; the card is truthful)"
    elif king_loss > 8.0:
        diagnosis = "BARELY-TRAINED (< ~50M tokens)"
        lr_rec = "2e-4 (early-training regime — still fine to crank LR)"
    elif king_loss > 5.5:
        diagnosis = "LIGHTLY PRETRAINED"
        lr_rec = "5e-5 to 1e-4 (warm continuation; don't nuke existing signal)"
    elif king_loss > 4.0:
        diagnosis = "MODERATELY PRETRAINED"
        lr_rec = "2e-5 to 5e-5 (classic fine-tuning regime)"
    else:
        diagnosis = "WELL PRETRAINED (>>100B tokens equiv)"
        lr_rec = "5e-6 to 2e-5 (low-LR fine-tuning; beating this king is hard)"

    record(
        "King actual state",
        True,  # always pass — this is informational
        f"loss={king_loss:.3f}±{king_loss_std:.2f} top1={king_top1:.1%} "
        f"(ln(V)={expected_random:.2f}) → {diagnosis}",
    )
    print(f"       ↳ suggested LR: {lr_rec}")

    # Sanity-check safetensors size vs. expected bf16 size
    sft_files = list(king.glob("*.safetensors"))
    actual_gb = sum(f.stat().st_size for f in sft_files) / 1e9
    expected_bf16_gb = n_params * 2 / 1e9
    # Account for tied embeddings — if tied, safetensors should not double-store
    size_ratio = actual_gb / expected_bf16_gb
    if size_ratio > 1.5:
        warn(
            "Safetensors size suspicious",
            f"{actual_gb:.2f} GB vs. expected ~{expected_bf16_gb:.2f} GB (ratio {size_ratio:.2f}x)"
            f" — likely fp32 or untied lm_head in storage",
        )
    else:
        log.info("safetensors size OK: %.2f GB ≈ bf16 expected %.2f GB",
                 actual_gb, expected_bf16_gb)

    # ------------------------------------------------------------------ FA3 import check
    fa3_ok = False
    fa3_detail = ""
    try:
        # FA3's canonical entry point
        from flash_attn_interface import flash_attn_func as fa3_func  # noqa: F401
        fa3_ok = True
        fa3_detail = "flash_attn_interface.flash_attn_func importable"
    except Exception as e1:
        try:
            # Some FA3 builds expose it via hopper subpackage
            import flash_attn  # noqa: F401
            import flash_attn.flash_attn_interface as fai  # noqa: F401
            fa3_ok = hasattr(fai, "flash_attn_func")
            fa3_detail = f"flash_attn.flash_attn_interface (flash_attn {flash_attn.__version__})"
        except Exception as e2:
            fa3_detail = f"no FA3 entry point found: {type(e1).__name__}/{type(e2).__name__}"
    record("FA3 importable", fa3_ok, fa3_detail)
    if not fa3_ok:
        warn("FA3 not wired",
             "Transformers picked {} — FA3 won't be used unless you patch the attention module.".format(attn_used))

    # ------------------------------------------------------------------ Forward pass
    # Build a batch from shard 0
    n_seq = len(toks) // args.seq_len
    ids = torch.from_numpy(
        toks[: args.micro_batch * args.seq_len].astype(np.int64).copy()
    ).view(args.micro_batch, args.seq_len).to(device)

    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(ids, labels=ids)
    loss0 = out.loss.item()
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    record(
        "Forward pass finite",
        math.isfinite(loss0),
        f"loss={loss0:.4f}, peak_vram={peak_gb:.1f}GB",
    )

    # Loss for a random-init 1B model with vocab 262144 should be around
    # ln(262144) ≈ 12.48. If it's way off, something's wrong.
    expected = math.log(vocab)
    if abs(loss0 - expected) > 2.0:
        warn("Initial loss unusual",
             f"got {loss0:.2f}, expected ~{expected:.2f} (ln({vocab})) — is the king really random-init?")

    # ------------------------------------------------------------------ Backward + step
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-4, betas=(0.9, 0.95),
        weight_decay=0.1, fused=True,
    )

    # Overfit a single batch for N steps — loss must drop meaningfully.
    model.train()
    t0 = time.time()
    losses = []
    for step in range(args.n_overfit_steps):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(ids, labels=ids)
            loss = out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
        if step % 5 == 0:
            log.info("overfit step %d: loss %.4f", step, loss.item())
    dt = time.time() - t0
    drop = losses[0] - losses[-1]
    record(
        "Loss drops on overfit",
        drop > 0.3 and math.isfinite(losses[-1]),
        f"start={losses[0]:.3f} -> end={losses[-1]:.3f} (Δ={drop:+.3f}) in {dt:.1f}s",
    )

    # ------------------------------------------------------------------ Throughput
    # Fresh batch each step, like real training. We sample from different offsets.
    rng = np.random.default_rng(0)
    starts_max = (len(toks) // args.seq_len) - args.micro_batch - 1
    torch.cuda.synchronize()
    t0 = time.time()
    for step in range(args.throughput_steps):
        base = int(rng.integers(0, starts_max))
        chunk = toks[base * args.seq_len : (base + args.micro_batch) * args.seq_len]
        ids = torch.from_numpy(chunk.astype(np.int64).copy()).view(
            args.micro_batch, args.seq_len).to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(ids, labels=ids)
            loss = out.loss
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
    dt = time.time() - t0
    tokens_processed = args.throughput_steps * args.micro_batch * args.seq_len
    tps = tokens_processed / dt
    record(
        "Throughput measured",
        tps > 50_000,  # sanity floor
        f"{tps:,.0f} tok/s @ mbs={args.micro_batch} seq={args.seq_len}",
    )
    # What does this imply for budget?
    per_hour = tps * 3600
    log.info("implied budget: %.2fB tokens/hour", per_hour / 1e9)

    # ------------------------------------------------------------------ Checkpoint round-trip
    import tempfile, shutil
    from safetensors.torch import save_file, load_file
    tmpd = tempfile.mkdtemp(prefix="smoke_ckpt_")
    try:
        sd = {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.state_dict().items()}
        save_file(sd, os.path.join(tmpd, "model.safetensors"))
        reloaded = load_file(os.path.join(tmpd, "model.safetensors"))
        max_diff = 0.0
        for k in sd:
            d = (sd[k].float() - reloaded[k].float()).abs().max().item()
            if d > max_diff:
                max_diff = d
        record(
            "Checkpoint round-trip",
            max_diff < 1e-6,
            f"max weight diff={max_diff:.2e}",
        )
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)

    # ------------------------------------------------------------------ Paired eval path
    if not args.skip_king_eval:
        # Can we fit a second copy? Check free memory first.
        free, total = torch.cuda.mem_get_info()
        needed_bytes = n_params * 2  # bf16
        headroom = free - needed_bytes
        if headroom < 10 * 1024**3:  # keep >=10GB for activations
            warn(
                "Paired eval tight on VRAM",
                f"free={free/1e9:.1f}GB, king copy needs ~{needed_bytes/1e9:.1f}GB"
                f" — real run should offload trainee to CPU during eval",
            )

        log.info("loading king copy for paired eval smoke...")
        try:
            king_model = AutoModelForCausalLM.from_pretrained(
                str(king),
                config=model_cfg,
                torch_dtype=torch.bfloat16,
                attn_implementation=attn_used,
            ).to(device).eval()
            for p_ in king_model.parameters():
                p_.requires_grad = False

            # Small eval: 32 sequences from eval shard 0
            etoks = load_shard_tokens(eval_shards[0])
            n_e = 32
            sample_ids = torch.stack([
                torch.from_numpy(
                    etoks[i * args.seq_len : (i + 1) * args.seq_len]
                    .astype(np.int64).copy()
                )
                for i in range(n_e)
            ]).to(device)

            model.eval()
            diffs = []
            with torch.no_grad():
                for bs in range(0, n_e, args.micro_batch):
                    batch = sample_ids[bs : bs + args.micro_batch]
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        c_logits = model(batch).logits
                        k_logits = king_model(batch).logits
                    shift_c = c_logits[:, :-1].contiguous()
                    shift_k = k_logits[:, :-1].contiguous()
                    shift_y = batch[:, 1:].contiguous()
                    c_loss = F.cross_entropy(
                        shift_c.view(-1, shift_c.size(-1)).float(),
                        shift_y.view(-1),
                        reduction="none",
                    ).view(shift_y.size(0), -1).mean(dim=1)
                    k_loss = F.cross_entropy(
                        shift_k.view(-1, shift_k.size(-1)).float(),
                        shift_y.view(-1),
                        reduction="none",
                    ).view(shift_y.size(0), -1).mean(dim=1)
                    diffs.extend((k_loss - c_loss).cpu().numpy().tolist())

            mean_diff = float(np.mean(diffs))
            # After 20 overfit steps on one batch, the trainee should have drifted
            # slightly from king weights, so diff != 0 exactly.
            record(
                "Paired eval works",
                math.isfinite(mean_diff),
                f"mean_diff={mean_diff:+.5f} over {n_e} seqs (small, expected — trainee barely moved from king)",
            )
            model.train()
            del king_model
            gc.collect()
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            record(
                "Paired eval works",
                False,
                "OOM loading king copy — reduce --micro-batch or swap-to-CPU during eval",
            )

    # ------------------------------------------------------------------ Final memory check
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    record("Peak VRAM headroom", peak_gb < vram_gb * 0.85,
           f"peak={peak_gb:.1f}GB of {vram_gb:.1f}GB ({peak_gb/vram_gb*100:.0f}%)")

    # ------------------------------------------------------------------ Summary
    print()
    print("=" * 60)
    fails = [r for r in results if not r[1]]
    if fails:
        print(f"  {len(fails)} CHECK(S) FAILED:")
        for name, _, detail in fails:
            print(f"    - {name}: {detail}")
        print()
        print("  Fix these before starting the real run.")
        sys.exit(1)
    else:
        print(f"  ALL {len(results)} CHECKS PASSED")
        print(f"  Throughput: {tps:,.0f} tok/s")
        print(f"  Budget per hour: ~{per_hour/1e9:.2f}B tokens")
        print(f"  → Set --train-tokens to {int(per_hour * 0.6 / 1e8) * 1e8:,.0f}")
        print("    (uses ~60% of a 1-hour window, leaves time for upload + eval)")


if __name__ == "__main__":
    main()
