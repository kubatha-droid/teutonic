"""
Single-GPU Teutonic trainer for B200.

Design points:
  * Checkpoints everything needed for bit-exact resume after spot disruption:
    model, optimizer, scheduler, RNG states, dataloader cursor, shard pool.
  * Keeps a rolling window of last-K checkpoints + a symlink to best-by-val.
  * Runs a validator-shaped held-out eval on shards excluded from training.
  * Produces an "upload this" pointer so the submission script knows what to push.
  * Applies Liger kernel (FusedLinearCrossEntropy for 262K vocab memory savings
    + RMSNorm/RoPE/GeGLU kernels for speed) — weights are unaffected.
  * Pre-submit norm check ensures the checkpoint won't trip the validator's
    weight-norm guard (L2 ratio ≤ 5× king's).

Usage (continued pretraining of CargoHull king — Option B, 800M tokens):
  python train_king.py \
      --king-dir /root/teutonic/repo_cache/CargoHull__Teutonic-I-bin \
      --shards-dir /root/teutonic/shards \
      --eval-shards-dir /root/teutonic/shards/for_eval_not_for_training \
      --out-dir /root/teutonic/run_001 \
      --train-tokens 800_000_000 \
      --global-batch-tokens 1_048_576 \
      --micro-batch 12 \                       # B200 throughput sweet spot
      --seq-len 2048 \
      --lr 2e-5 --min-lr 2e-6 \                # low LR for well-trained king
      --warmup-steps 60 \                      # ~7.5% of 800 steps
      --ckpt-every-steps 100 \
      --keep-last 3 \
      --eval-every-steps 100 \
      --eval-n 4000
"""

import argparse
import hashlib
import json
import logging
import os
import random
import shutil
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file, load_file
from transformers import AutoModelForCausalLM, AutoConfig

log = logging.getLogger("train_king")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")


# ---------------------------------------------------------------------------
# FA2 verification — fail hard if any attention layer falls back to SDPA.
# ---------------------------------------------------------------------------
#
# Gemma 3 has two attention types interleaved: sliding_attention (5 per 6
# layers) and full_attention (1 per 6). Both must use FA2.  On some
# transformers versions, sliding-window layers silently fall back to SDPA
# which costs ~15% throughput with no error, only a log line that's easy to
# miss. This function inspects every attention module after load.

def _verify_fa2_everywhere(model, label):
    impls = {}
    for name, module in model.named_modules():
        if not name.endswith(("self_attn", "attention")):
            continue
        impl = getattr(module, "_attn_implementation", None)
        cfg = getattr(module, "config", None)
        if impl is None and cfg is not None:
            impl = getattr(cfg, "_attn_implementation", None)
        if impl is not None:
            impls.setdefault(impl, []).append(name)

    if not impls:
        log.warning("[%s] could not introspect attention layers — "
                    "watch training logs for 'Using flash_attention_2'", label)
        return

    summary = ", ".join(f"{k}×{len(v)}" for k, v in impls.items())
    log.info("[%s] attention implementations: %s", label, summary)

    non_fa2 = {k: v for k, v in impls.items() if k != "flash_attention_2"}
    if non_fa2:
        log.error("[%s] SILENT FALLBACK DETECTED — layers not on FA2:", label)
        for impl, names in non_fa2.items():
            for n in names[:5]:
                log.error("    %s: %s", impl, n)
        raise RuntimeError(
            f"[{label}] some attention layers fell back to {list(non_fa2)}. "
            "Training would be silently slow. Fix the FA2 install or the "
            "Gemma3 attn dispatch before continuing."
        )


# ---------------------------------------------------------------------------
# Pre-submit norm check — mirrors the validator's weight-norm guard.
# ---------------------------------------------------------------------------
#
# The validator rejects challengers with any per-parameter L2 norm ratio > 5.0.
# We check with a safety margin (default 4.0) before promoting a checkpoint as
# "best" — this ensures our uploaded model won't be rejected for norm violation.
# Non-finite values also fail (validator rejects these explicitly).

@torch.no_grad()
def _check_norm_ratios(model, king_param_norms, max_ratio):
    """Compare current model's per-param L2 norms against the king's snapshot.

    Returns (ok, worst_ratio, worst_name) — ok is False if any param is
    non-finite or exceeds max_ratio.
    """
    worst_ratio = 0.0
    worst_name = "<none>"
    has_nonfinite = False

    # torch.compile wraps model; unwrap to get stable param names
    raw = model._orig_mod if hasattr(model, "_orig_mod") else model

    for name, param in raw.named_parameters():
        if not torch.isfinite(param.data).all():
            log.error("norm check: non-finite values in %s", name)
            has_nonfinite = True
            continue

        king_norm = king_param_norms.get(name)
        if king_norm is None or king_norm < 1e-8:
            continue

        c_norm = torch.linalg.vector_norm(param.data.float()).item()
        ratio = c_norm / king_norm

        if ratio > worst_ratio:
            worst_ratio = ratio
            worst_name = name

    if has_nonfinite:
        return False, worst_ratio, worst_name
    if worst_ratio > max_ratio:
        return False, worst_ratio, worst_name
    return True, worst_ratio, worst_name


# ---------------------------------------------------------------------------
# Shard I/O — .npy format (flat 1D array of token IDs, uint32 on this dataset)
# ---------------------------------------------------------------------------
#
# Your 20 downloaded shards are numpy .npy files (flat uint32 arrays).
# The loader memmaps them — no copy, negligible memory.


def load_shard_tokens(path: Path) -> np.ndarray:
    """Memmap a .npy shard. Returns 1D array of token IDs."""
    return np.load(path, mmap_mode="r")


# ---------------------------------------------------------------------------
# Dataloader — samples sequences across a pool of training shards
# ---------------------------------------------------------------------------

class ShardPoolLoader:
    """
    Samples fixed-length sequences uniformly across a pool of shards.

    Determinism: given the same (seed, cursor) pair you get the same sequences.
    This matters for resume after a crash: we save the cursor, and on load we
    re-seed the RNG to the same state.
    """

    def __init__(self, shard_paths, seq_len, seed, cursor=0):
        self.seq_len = seq_len
        self.shard_paths = [Path(p) for p in shard_paths]
        self.shards = [load_shard_tokens(p) for p in self.shard_paths]
        self.shard_nseq = [len(t) // seq_len for t in self.shards]
        self.total_seq = sum(self.shard_nseq)
        self.seed = seed
        self.cursor = cursor  # how many sequences we've already served
        log.info("loader: %d shards, %d total seqs of len %d (%.2fB tokens)",
                 len(self.shards), self.total_seq, seq_len,
                 self.total_seq * seq_len / 1e9)

    def _rng_for_cursor(self):
        # A fresh RNG seeded by (seed, cursor) — order is reproducible on resume.
        seed_mat = f"{self.seed}:{self.cursor}".encode()
        h = int.from_bytes(hashlib.blake2b(seed_mat, digest_size=8).digest(),
                           "little")
        return np.random.Generator(np.random.PCG64(h))

    def next_batch(self, batch_size):
        """Return (batch_size, seq_len) int64 tensor on CPU."""
        rng = self._rng_for_cursor()
        out = np.empty((batch_size, self.seq_len), dtype=np.int64)
        # Weighted choice across shards by their sequence count
        weights = np.array(self.shard_nseq, dtype=np.float64)
        probs = weights / weights.sum()
        for i in range(batch_size):
            shard_idx = rng.choice(len(self.shards), p=probs)
            seq_idx = int(rng.integers(0, self.shard_nseq[shard_idx]))
            start = seq_idx * self.seq_len
            out[i] = self.shards[shard_idx][start : start + self.seq_len].astype(np.int64)
            self.cursor += 1
        return torch.from_numpy(out)


# ---------------------------------------------------------------------------
# Held-out eval — validator-shaped: paired log-loss diff on unseen shards
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_paired(model, king_model, eval_shard_paths, seq_len, n_sequences,
                micro_batch, seed):
    """
    Run the same kind of paired test the validator does, but on shards we held
    out from training. Returns (mean_diff, challenger_mean_loss, king_mean_loss).

    mean_diff = king_loss - challenger_loss.  Positive means we're winning.
    """
    model.eval()
    king_model.eval()

    # Build a deterministic list of (shard_idx, seq_idx) pairs.
    rng = np.random.Generator(np.random.PCG64(seed))
    shards = [load_shard_tokens(Path(p)) for p in eval_shard_paths]
    per_shard = [len(t) // seq_len for t in shards]
    total = sum(per_shard)
    n = min(n_sequences, total)
    # Sample global indices without replacement, then map to (shard, seq).
    flat = rng.choice(total, size=n, replace=False)
    starts = np.cumsum([0] + per_shard)
    pairs = []
    for f in flat:
        si = int(np.searchsorted(starts, f, side="right") - 1)
        pairs.append((si, int(f - starts[si])))

    diffs = []
    c_losses, k_losses = [], []
    for i in range(0, len(pairs), micro_batch):
        chunk = pairs[i : i + micro_batch]
        batch = np.stack([
            shards[si][sj * seq_len : (sj + 1) * seq_len].astype(np.int64)
            for si, sj in chunk
        ])
        ids = torch.from_numpy(batch).cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            c_logits = model(ids).logits
            k_logits = king_model(ids).logits
        # Per-sequence mean loss (matches validator granularity well enough
        # for selection decisions; validator uses per-token diffs).
        c_l = _per_seq_loss(c_logits, ids)
        k_l = _per_seq_loss(k_logits, ids)
        d = (k_l - c_l).detach().float().cpu().numpy()
        diffs.extend(d.tolist())
        c_losses.extend(c_l.detach().float().cpu().numpy().tolist())
        k_losses.extend(k_l.detach().float().cpu().numpy().tolist())

    model.train()
    return float(np.mean(diffs)), float(np.mean(c_losses)), float(np.mean(k_losses)), diffs


def _per_seq_loss(logits, ids):
    # Standard causal LM per-token CE, averaged over the sequence.
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = ids[:, 1:].contiguous()
    losses = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)).float(),
        shift_labels.view(-1),
        reduction="none",
    ).view(shift_labels.size(0), -1)
    return losses.mean(dim=1)


def bootstrap_lcb(diffs, n_bootstrap=5000, alpha=0.001):
    """One-sided lower confidence bound on the mean of `diffs`."""
    arr = np.asarray(diffs)
    rng = np.random.default_rng(0)
    means = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        samp = arr[rng.integers(0, len(arr), size=len(arr))]
        means[b] = samp.mean()
    return float(np.quantile(means, alpha))


# ---------------------------------------------------------------------------
# Checkpoint I/O
# ---------------------------------------------------------------------------

def save_checkpoint(ckpt_dir: Path, model, optimizer, scheduler, scaler,
                    loader, step, best_val, king_config_path):
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_dir.with_name(ckpt_dir.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    # Model weights — safetensors, bf16, HF-loadable standalone.
    state_dict = {k: v.detach().to(torch.bfloat16).cpu()
                  for k, v in model.state_dict().items()}
    save_file(state_dict, str(tmp / "model.safetensors"))

    # Everything else goes in a single torch.save blob.
    torch.save({
        "step": step,
        "best_val": best_val,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "loader_cursor": loader.cursor,
        "loader_seed": loader.seed,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
        "numpy_rng": np.random.get_state(),
        "python_rng": random.getstate(),
    }, tmp / "training_state.pt")

    # Copy the king's config.json so the checkpoint is uploadable as-is.
    src = Path(king_config_path)
    if src.exists():
        shutil.copy(src, tmp / "config.json")
        for extra in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            e = src.parent / extra
            if e.exists():
                shutil.copy(e, tmp / extra)

    # Atomic rename: everything above is in the .tmp dir; promote in one op.
    os.rename(tmp, ckpt_dir)
    log.info("checkpoint saved: %s", ckpt_dir)


def load_checkpoint(ckpt_dir: Path, model, optimizer, scheduler, scaler, loader):
    state_dict = load_file(str(ckpt_dir / "model.safetensors"))
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        log.warning("load mismatch: missing=%d unexpected=%d",
                    len(missing), len(unexpected))

    blob = torch.load(ckpt_dir / "training_state.pt", map_location="cpu",
                      weights_only=False)
    optimizer.load_state_dict(blob["optimizer"])
    scheduler.load_state_dict(blob["scheduler"])
    if scaler is not None and blob.get("scaler") is not None:
        scaler.load_state_dict(blob["scaler"])

    loader.cursor = blob["loader_cursor"]
    loader.seed = blob["loader_seed"]

    torch.set_rng_state(blob["torch_rng"])
    torch.cuda.set_rng_state_all(blob["cuda_rng"])
    np.random.set_state(blob["numpy_rng"])
    random.setstate(blob["python_rng"])

    log.info("resumed from %s at step %d", ckpt_dir, blob["step"])
    return blob["step"], blob["best_val"]


def prune_checkpoints(out_dir: Path, keep_last: int, best_step: int):
    """Keep the most recent `keep_last` step_X dirs plus the best one."""
    ckpts = sorted(out_dir.glob("step_*"),
                   key=lambda p: int(p.name.split("_")[1]))
    keep = set(c.name for c in ckpts[-keep_last:])
    keep.add(f"step_{best_step}")
    for c in ckpts:
        if c.name not in keep:
            log.info("pruning old ckpt: %s", c)
            shutil.rmtree(c)


def latest_checkpoint(out_dir: Path):
    ckpts = sorted(out_dir.glob("step_*"),
                   key=lambda p: int(p.name.split("_")[1]))
    return ckpts[-1] if ckpts else None


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------

def cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps,
                                min_ratio):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        import math
        cos = 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
        return min_ratio + (1 - min_ratio) * cos
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Signal handling — save on SIGTERM (spot preemption notice)
# ---------------------------------------------------------------------------

_STOP_REQUESTED = False

def _handle_term(signum, frame):
    global _STOP_REQUESTED
    log.warning("received signal %d — will checkpoint at next safe point", signum)
    _STOP_REQUESTED = True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--king-dir", required=True, help="Local path to king model (has config.json + safetensors)")
    p.add_argument("--shards-dir", required=True,
                   help="Directory with training shards (files only; subdirs ignored)")
    p.add_argument("--eval-shards-dir", required=True,
                   help="Directory with held-out eval shards (typically "
                        "~/teutonic/shards/for_eval_not_for_training)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--resume", action="store_true", help="Auto-resume from latest ckpt if present")

    # Option B: 800M tokens, fits in ~1.75 hours of pure compute at 127K tok/s
    p.add_argument("--train-tokens", type=int, default=800_000_000)
    p.add_argument("--global-batch-tokens", type=int, default=1_048_576)
    # 12 is the B200 throughput sweet spot with Liger+compile (126K tok/s)
    p.add_argument("--micro-batch", type=int, default=12)
    p.add_argument("--seq-len", type=int, default=2048)

    # LR range for continued pretraining of a well-trained (loss ~2.62) king
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--min-lr", type=float, default=2e-6)
    p.add_argument("--weight-decay", type=float, default=0.1)
    # 60 steps = ~7.5% of 800 total steps — short but gentle for warm-start
    p.add_argument("--warmup-steps", type=int, default=60)
    p.add_argument("--grad-clip", type=float, default=10000.0, help="Natural grad norm is ~1700 for this 904M-param 262K-vocab model; 1.0 would freeze training. 10000 effectively disables clip, catching only NaN spikes.")

    # Every 100 steps ≈ every ~13 min at 127K tok/s
    p.add_argument("--ckpt-every-steps", type=int, default=100)
    p.add_argument("--keep-last", type=int, default=3)
    p.add_argument("--eval-every-steps", type=int, default=100)
    p.add_argument("--eval-n", type=int, default=4000,
                   help="Sequences per held-out eval pass")
    p.add_argument("--eval-seed-offset", type=int, default=0,
                   help="Change to resample the held-out eval indices")

    # Pre-submit norm check — refuse best-ckpt promotion if any param norm
    # is more than this ratio of the king's. Validator's hard limit is 5.0.
    p.add_argument("--norm-ratio-max", type=float, default=4.0,
                   help="Max per-param norm ratio vs king before rejecting ckpt as best "
                        "(validator hard limit is 5.0; we keep 20%% safety margin)")

    p.add_argument("--seed", type=int, default=42)

    # Liger kernel — applies FusedLinearCrossEntropy for 262K vocab memory
    # savings + RMSNorm/RoPE/GeGLU kernels for speed. Weights are unaffected.
    p.add_argument("--no-liger", action="store_true",
                   help="Disable Liger kernel patches (for debugging)")

    # torch.compile — "default" is the tested sweet spot for FA2 on B200
    p.add_argument("--compile-mode", default="default",
                   choices=["default", "reduce-overhead", "max-autotune"])
    p.add_argument("--no-compile", action="store_true",
                   help="Disable torch.compile entirely (for debugging)")

    args = p.parse_args()

    signal.signal(signal.SIGTERM, _handle_term)
    signal.signal(signal.SIGUSR1, _handle_term)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Shard layout -------------------------------------------------------
    # Training shards and held-out eval shards live in SEPARATE directories.
    # We deliberately don't do a seed-based split anymore — that would create
    # silent bugs if the user's directory layout changed between runs.
    shards_dir = Path(args.shards_dir).expanduser()
    eval_dir = Path(args.eval_shards_dir).expanduser()

    # Training shards: files-only in shards_dir (skip subdirectories like
    # ~/teutonic/shards/for_eval_not_for_training/ and diagnostic_only/)
    train_shards = sorted(
        p for p in shards_dir.iterdir()
        if p.is_file() and p.suffix == ".npy"
    )
    eval_shards = sorted(
        p for p in eval_dir.iterdir()
        if p.is_file() and p.suffix == ".npy"
    )

    assert len(train_shards) >= 5, \
        f"need at least 5 training shards in {shards_dir}, found {len(train_shards)}"
    assert len(eval_shards) >= 1, \
        f"need at least 1 eval shard in {eval_dir}, found {len(eval_shards)}"

    log.info("train shards: %d from %s", len(train_shards), shards_dir)
    log.info("eval  shards: %d from %s (%s)",
             len(eval_shards), eval_dir, [p.name for p in eval_shards])

    # Persist a record of which shards were used (for audit / resume check)
    split_file = out_dir / "shard_split.json"
    split_file.write_text(json.dumps({
        "train_shards_dir": str(shards_dir),
        "eval_shards_dir": str(eval_dir),
        "train": [str(p) for p in train_shards],
        "eval": [str(p) for p in eval_shards],
    }, indent=2))

    # --- Model ----------------------------------------------------------------
    # Apply Liger kernel patches BEFORE loading — they monkey-patch the Gemma3
    # module classes, so the model instantiated below uses the patched versions.
    # This saves ~20% memory and gives ~30% throughput boost for 262K-vocab
    # models. Weights are untouched; validator doesn't see it.
    if not args.no_liger:
        from liger_kernel.transformers import apply_liger_kernel_to_gemma3_text
        apply_liger_kernel_to_gemma3_text(
            rope=True,
            rms_norm=True,
            geglu=True,
            cross_entropy=False,             # use fused version below
            fused_linear_cross_entropy=True, # big memory saver for large vocab
        )
        log.info("Liger patches applied (rope, rms_norm, geglu, fused_linear_cross_entropy)")

    log.info("loading king model from %s", args.king_dir)
    config = AutoConfig.from_pretrained(args.king_dir)
    if hasattr(config, "use_cache"):
        config.use_cache = False

    # FA2 required. No silent SDPA fallback on sliding-window layers —
    # that's the ~15% throughput footgun.
    model = AutoModelForCausalLM.from_pretrained(
        args.king_dir, config=config, torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    ).cuda()

    # Verify all attention layers actually got FA2 (not SDPA)
    _verify_fa2_everywhere(model, "trainee")

    # Keep a frozen king for the paired eval and for pre-submit norm check.
    # ~1.8 GB weight + activations during eval — fits comfortably on B200.
    king_model = AutoModelForCausalLM.from_pretrained(
        args.king_dir, config=config, torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    ).cuda().eval()
    for p_ in king_model.parameters():
        p_.requires_grad = False

    # Snapshot king's parameter norms for later norm-ratio check. We snapshot
    # now (before any training happens) rather than relying on king_model
    # staying intact — defensive programming.
    king_param_norms = {
        name: torch.linalg.vector_norm(p.data.float()).item()
        for name, p in king_model.named_parameters()
    }

    # B200 systems flags
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    # torch.compile — "default" is the tested FA2-compatible mode on B200.
    # max-autotune has been flaky; reduce-overhead saves CPU-side overhead but
    # gives smaller improvement. Start at "default" unless profiling says otherwise.
    if not args.no_compile:
        log.info("applying torch.compile(mode=%s)", args.compile_mode)
        model = torch.compile(model, mode=args.compile_mode, dynamic=False)

    # --- Optimizer & schedule -------------------------------------------------
    micro_tokens = args.micro_batch * args.seq_len
    accum = max(1, args.global_batch_tokens // micro_tokens)
    actual_global = accum * micro_tokens
    total_steps = args.train_tokens // actual_global
    log.info("micro_tokens=%d accum=%d global=%d total_steps=%d",
             micro_tokens, accum, actual_global, total_steps)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95),
        weight_decay=args.weight_decay, fused=True,
    )
    scheduler = cosine_schedule_with_warmup(
        optimizer, args.warmup_steps, total_steps, args.min_lr / args.lr
    )
    scaler = None  # bf16 needs no scaler

    # --- Dataloader -----------------------------------------------------------
    loader = ShardPoolLoader(
        train_shards, args.seq_len, seed=args.seed,
    )

    # --- Resume ---------------------------------------------------------------
    start_step = 0
    best_val = -float("inf")  # higher mean_diff is better
    best_step = -1
    if args.resume:
        latest = latest_checkpoint(out_dir)
        if latest is not None:
            start_step, best_val = load_checkpoint(
                latest, model, optimizer, scheduler, scaler, loader
            )
            # Recover best_step from the best pointer if it exists
            bp = out_dir / "best_ckpt.txt"
            if bp.exists():
                best_step = int(bp.read_text().strip().split("_")[1])

    # --- Train loop -----------------------------------------------------------
    step = start_step
    optimizer.zero_grad(set_to_none=True)

    t0 = time.time()
    window_loss = 0.0
    window_tokens = 0
    window_micro_batches = 0
    last_grad_norm = 0.0

    while step < total_steps:
        for _ in range(accum):
            ids = loader.next_batch(args.micro_batch).cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(ids, labels=ids)
                loss = out.loss / accum
            loss.backward()
            window_loss += loss.item() * accum
            window_tokens += args.micro_batch * args.seq_len
            window_micro_batches += 1

        last_grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), args.grad_clip
        ).item()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1

        if step % 10 == 0:
            dt = time.time() - t0
            tps = window_tokens / dt if dt > 0 else 0
            mean_loss = window_loss / max(1, window_micro_batches)
            log.info(
                "step %d/%d | loss %.4f | grad %.1f | %.0f tok/s | lr %.2e",
                step, total_steps, mean_loss, last_grad_norm, tps,
                scheduler.get_last_lr()[0],
            )
            t0 = time.time()
            window_loss = 0.0
            window_tokens = 0
            window_micro_batches = 0

        # --- Eval ---
        if step % args.eval_every_steps == 0 or step == total_steps:
            eval_seed = int(hashlib.blake2b(
                f"eval:{step}:{args.eval_seed_offset}".encode(),
                digest_size=8,
            ).digest().hex(), 16)
            mean_diff, c_loss, k_loss, diffs = eval_paired(
                model, king_model, eval_shards,
                args.seq_len, args.eval_n,
                args.micro_batch * 4,  # eval uses larger micro since no grads
                seed=eval_seed,
            )
            lcb = bootstrap_lcb(diffs, n_bootstrap=2000, alpha=0.001)
            log.info("EVAL step %d: chall=%.4f king=%.4f diff=%+.5f lcb@0.001=%+.5f",
                     step, c_loss, k_loss, mean_diff, lcb)

            # Track best by LCB (what validator actually cares about), but
            # only if the model also passes the validator's norm-ratio check.
            # A checkpoint with superior loss but bad norms would be rejected
            # at submission — better to know now than after uploading.
            if lcb > best_val:
                norm_ok, worst_ratio, worst_name = _check_norm_ratios(
                    model, king_param_norms, args.norm_ratio_max,
                )
                if norm_ok:
                    best_val = lcb
                    best_step = step
                    (out_dir / "best_ckpt.txt").write_text(f"step_{step}")
                    log.info("  -> new best! (worst norm ratio %.3fx on %s)",
                             worst_ratio, worst_name)
                else:
                    log.warning(
                        "  -> lcb improved BUT norm check failed "
                        "(%s at %.3fx, limit %.1fx). Not promoting to best.",
                        worst_name, worst_ratio, args.norm_ratio_max,
                    )
                    log.warning(
                        "     If this persists, reduce LR or add stronger "
                        "weight decay."
                    )

            # Persist eval history for curve plotting
            with open(out_dir / "eval_log.jsonl", "a") as fh:
                fh.write(json.dumps({
                    "step": step, "mean_diff": mean_diff, "lcb": lcb,
                    "chall_loss": c_loss, "king_loss": k_loss,
                    "lr": scheduler.get_last_lr()[0],
                }) + "\n")

        # --- Checkpoint ---
        if step % args.ckpt_every_steps == 0 or step == total_steps or _STOP_REQUESTED:
            ckpt = out_dir / f"step_{step}"
            save_checkpoint(
                ckpt, model, optimizer, scheduler, scaler,
                loader, step, best_val,
                king_config_path=Path(args.king_dir) / "config.json",
            )
            prune_checkpoints(out_dir, args.keep_last,
                              best_step if best_step >= 0 else step)
            if _STOP_REQUESTED:
                log.warning("stopping cleanly per signal")
                sys.exit(0)

    log.info("training done. best step=%d best_lcb=%.5f",
             best_step, best_val)
    log.info("UPLOAD: %s", out_dir / f"step_{best_step}"
             if best_step >= 0 else "no eval wins — do not submit")


if __name__ == "__main__":
    main()
