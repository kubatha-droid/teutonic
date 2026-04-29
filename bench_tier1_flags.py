"""
Teutonic SN3 — Tier 1 BISECTION benchmark on 8x B200.

Tier 1 as implemented landed at 321K tok/s — WORSE than the sweep's 350K. Something
we turned on (Liger / SHARD_GRAD_OP / ckpt-off / no_sync) is net-negative. This script
isolates which one by running with CLI flags.

Each run: 10 warmup + 50 timed steps (~3 min, ~$1).

Usage:
    torchrun --standalone --nproc_per_node=8 bench_tier1_flags.py \\
        --shard ~/teutonic/shards/sweep/shard_000333.npy \\
        --tag A --config tier1

Configs:
  tier1       : Liger on,  SHARD_GRAD_OP, ckpt off, no_sync on   (current — regression)
  no-liger    : Liger OFF, SHARD_GRAD_OP, ckpt off, no_sync on   (isolate Liger cost)
  full-shard  : Liger on,  FULL_SHARD,    ckpt off, no_sync on   (isolate sharding cost)
  ckpt-on     : Liger on,  SHARD_GRAD_OP, ckpt ON,  no_sync on   (isolate ckpt-off cost)
  no-nosync   : Liger on,  SHARD_GRAD_OP, ckpt off, no_sync OFF  (isolate no_sync cost)
  sweep-like  : Liger OFF, FULL_SHARD,    ckpt ON,  no_sync off  (replicate sweep — sanity)

Writes results to ~/teutonic/bench_results/<tag>.json for post-hoc comparison.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy, BackwardPrefetch
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

# --------------------------------------------------------------------------
# Early parse of --config so we know whether to apply Liger patches
# (Liger must be applied BEFORE `from transformers import ...`)
# --------------------------------------------------------------------------

def _peek_config():
    for i, a in enumerate(sys.argv):
        if a == "--config" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return "tier1"

CFG_NAME = _peek_config()

# Config flag resolution
CFG_TABLE = {
    "tier1":      dict(liger=True,  full_shard=False, ckpt=False, no_sync=True),
    "no-liger":   dict(liger=False, full_shard=False, ckpt=False, no_sync=True),
    "full-shard": dict(liger=True,  full_shard=True,  ckpt=False, no_sync=True),
    "ckpt-on":    dict(liger=True,  full_shard=False, ckpt=True,  no_sync=True),
    "no-nosync":  dict(liger=True,  full_shard=False, ckpt=False, no_sync=False),
    "sweep-like": dict(liger=False, full_shard=True,  ckpt=True,  no_sync=False),
}
if CFG_NAME not in CFG_TABLE:
    print(f"ERROR: unknown --config {CFG_NAME!r}. Valid: {list(CFG_TABLE)}", file=sys.stderr)
    sys.exit(1)
CFG = CFG_TABLE[CFG_NAME]

# Apply Liger ops BEFORE transformers imports if enabled
if CFG["liger"]:
    from liger_kernel.transformers import apply_liger_kernel_to_gemma3_text
    apply_liger_kernel_to_gemma3_text(
        rope=True,
        rms_norm=True,
        geglu=True,
        cross_entropy=False,
        fused_linear_cross_entropy=False,  # auto-patch broken on transformers 5.x; install manually
    )
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
    from transformers.models.gemma3.modeling_gemma3 import Gemma3ForCausalLM
    from transformers.modeling_outputs import CausalLMOutputWithPast

    def _liger_causal_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        cache_position=None,
        logits_to_keep=0,
        **kwargs,
    ):
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache if use_cache is not None else False,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            cache_position=cache_position,
            **kwargs,
        )
        hidden_states = outputs[0]
        if labels is not None:
            shift_hidden = hidden_states[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            H = shift_hidden.size(-1)
            flat_hidden = shift_hidden.view(-1, H)
            flat_labels = shift_labels.view(-1)
            loss_fn = LigerFusedLinearCrossEntropyLoss()
            loss = loss_fn(self.lm_head.weight, flat_hidden, flat_labels)
            return CausalLMOutputWithPast(
                loss=loss, logits=None,
                past_key_values=None,
                hidden_states=outputs.hidden_states if output_hidden_states else None,
                attentions=None,
            )
        logits = self.lm_head(hidden_states)
        return CausalLMOutputWithPast(
            loss=None, logits=logits,
            past_key_values=None,
            hidden_states=outputs.hidden_states if output_hidden_states else None,
            attentions=None,
        )
    Gemma3ForCausalLM.forward = _liger_causal_forward

from transformers import AutoConfig, AutoModelForCausalLM  # noqa: E402

# --------------------------------------------------------------------------
# Fixed configuration (main-run batch shape)
# --------------------------------------------------------------------------
BASE_MODEL = "unconst/Teutonic-I"
SEQ_LEN = 2048
PER_GPU_BATCH = 16
GRAD_ACCUM = 4
LR = 1e-4
WARMUP_STEPS = 10
TIMED_STEPS = 50
TOTAL_STEPS = WARMUP_STEPS + TIMED_STEPS
ADAM_BETAS = (0.9, 0.95)
WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0


def setup_dist() -> tuple[int, int, int]:
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", init_method="env://")
    return rank, local_rank, world_size


def rank0(msg: str, rank: int) -> None:
    if rank == 0:
        print(msg, flush=True)


def build_model(local_rank: int, rank: int, cfg: dict) -> FSDP:
    rank0(f"[model] loading {BASE_MODEL} (liger={cfg['liger']})", rank)
    config = AutoConfig.from_pretrained(BASE_MODEL)
    config._attn_implementation = "sdpa"

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        config=config,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False

    # Find decoder layer class
    decoder_layer_cls = None
    for module in model.modules():
        if "DecoderLayer" in module.__class__.__name__:
            decoder_layer_cls = module.__class__
            break
    if decoder_layer_cls is None:
        raise RuntimeError("Could not find DecoderLayer class")

    # Activation checkpointing (applied BEFORE FSDP wrap)
    if cfg["ckpt"]:
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
            apply_activation_checkpointing, checkpoint_wrapper, CheckpointImpl,
        )
        non_reentrant = functools.partial(
            checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT,
        )
        apply_activation_checkpointing(
            model, checkpoint_wrapper_fn=non_reentrant,
            check_fn=lambda m: isinstance(m, decoder_layer_cls),
        )
        rank0("[model] activation checkpointing ENABLED", rank)
    else:
        rank0("[model] activation checkpointing DISABLED", rank)

    wrap_policy = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={decoder_layer_cls},
    )
    mp_policy = MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        buffer_dtype=torch.bfloat16,
    )

    sharding = ShardingStrategy.FULL_SHARD if cfg["full_shard"] else ShardingStrategy.SHARD_GRAD_OP
    rank0(f"[model] sharding strategy: {sharding.name}", rank)

    fsdp_model = FSDP(
        model,
        sharding_strategy=sharding,
        auto_wrap_policy=wrap_policy,
        mixed_precision=mp_policy,
        backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
        device_id=torch.cuda.current_device(),
        use_orig_params=True,
        sync_module_states=True,
    )
    return fsdp_model


def load_batches(shard_path: Path, rank: int, world_size: int, n_steps: int) -> torch.Tensor:
    arr = np.load(shard_path, mmap_mode="r")
    n_seqs_total = arr.shape[0] // SEQ_LEN
    arr2d = arr[: n_seqs_total * SEQ_LEN].reshape(n_seqs_total, SEQ_LEN)

    seqs_needed_per_rank = n_steps * GRAD_ACCUM * PER_GPU_BATCH
    seqs_needed_global = seqs_needed_per_rank * world_size
    if seqs_needed_global > n_seqs_total:
        raise RuntimeError(f"Shard has {n_seqs_total} seqs, need {seqs_needed_global}")

    rng = np.random.default_rng(seed=12345)
    perm = rng.permutation(n_seqs_total)[:seqs_needed_global]
    my_indices = perm[rank::world_size][:seqs_needed_per_rank]
    batch_np = np.asarray(arr2d[my_indices], dtype=np.int64)
    return torch.from_numpy(batch_np).pin_memory()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=Path, required=True)
    parser.add_argument("--config", type=str, required=True,
                        choices=list(CFG_TABLE.keys()))
    parser.add_argument("--tag", type=str, required=True,
                        help="identifier for this run's output file")
    parser.add_argument("--out-dir", type=Path,
                        default=Path("/root/teutonic/bench_results"))
    args = parser.parse_args()

    # TF32 flags (kept on for all configs — cheap)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    rank, local_rank, world_size = setup_dist()
    try:
        tokens_per_step = PER_GPU_BATCH * GRAD_ACCUM * world_size * SEQ_LEN
        rank0("=" * 72, rank)
        rank0(f"BISECTION BENCHMARK — tag={args.tag} config={args.config}", rank)
        rank0(f"  flags: liger={CFG['liger']}  full_shard={CFG['full_shard']}  "
              f"ckpt={CFG['ckpt']}  no_sync={CFG['no_sync']}", rank)
        rank0(f"  batch shape: {PER_GPU_BATCH}x{SEQ_LEN}x{GRAD_ACCUM}accum "
              f"x {world_size}gpu = {tokens_per_step:,} tok/step", rank)
        rank0(f"  steps: {WARMUP_STEPS} warmup + {TIMED_STEPS} timed", rank)
        rank0("=" * 72, rank)

        rank0("[data] preloading...", rank)
        batch_store = load_batches(args.shard, rank, world_size, TOTAL_STEPS)
        batch_store = batch_store.view(TOTAL_STEPS, GRAD_ACCUM, PER_GPU_BATCH, SEQ_LEN)

        model = build_model(local_rank, rank, CFG)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LR, betas=ADAM_BETAS, eps=1e-8,
            weight_decay=WEIGHT_DECAY, fused=False,
        )

        step_times: list[float] = []
        losses: list[float] = []

        for step in range(TOTAL_STEPS):
            cur_lr = LR * (step + 1) / WARMUP_STEPS if step < WARMUP_STEPS else LR
            for g in optimizer.param_groups:
                g["lr"] = cur_lr
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0

            torch.cuda.synchronize()
            step_start = time.perf_counter()

            for accum_i in range(GRAD_ACCUM):
                is_last = (accum_i == GRAD_ACCUM - 1)
                # Apply no_sync conditionally
                if CFG["no_sync"] and not is_last:
                    ctx = model.no_sync()
                else:
                    ctx = contextlib.nullcontext()
                with ctx:
                    batch = batch_store[step, accum_i].to(local_rank, non_blocking=True)
                    out = model(input_ids=batch, labels=batch)
                    loss = out.loss / GRAD_ACCUM
                    loss.backward()
                    step_loss += loss.detach().float().item() * GRAD_ACCUM

            model.clip_grad_norm_(GRAD_CLIP)
            optimizer.step()

            torch.cuda.synchronize()
            step_wall = time.perf_counter() - step_start

            if step >= WARMUP_STEPS:
                step_times.append(step_wall)
                losses.append(step_loss / GRAD_ACCUM)

            if rank == 0 and (step < 3 or step == WARMUP_STEPS - 1 or step % 10 == 0 or step == TOTAL_STEPS - 1):
                phase = "warmup" if step < WARMUP_STEPS else "timed "
                print(f"[{phase}] step {step:3d}/{TOTAL_STEPS}  "
                      f"loss={step_loss/GRAD_ACCUM:.4f}  dt={step_wall:.3f}s  "
                      f"tok/s={tokens_per_step/step_wall:,.0f}", flush=True)

        # Results
        if rank == 0:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            times = np.array(step_times)
            median_dt = float(np.median(times))
            mean_dt = float(np.mean(times))
            p05_dt = float(np.percentile(times, 5))
            p95_dt = float(np.percentile(times, 95))
            median_toks = tokens_per_step / median_dt
            peak_mem_gb = torch.cuda.max_memory_allocated() / 1e9
            first_loss = losses[0] if losses else None
            last_loss = losses[-1] if losses else None

            result = {
                "tag": args.tag,
                "config": args.config,
                "flags": CFG,
                "timed_steps": len(times),
                "median_step_ms": median_dt * 1000,
                "mean_step_ms": mean_dt * 1000,
                "p05_step_ms": p05_dt * 1000,
                "p95_step_ms": p95_dt * 1000,
                "median_tok_s": median_toks,
                "peak_mem_gb": peak_mem_gb,
                "first_timed_loss": first_loss,
                "last_timed_loss": last_loss,
                "tokens_per_step": tokens_per_step,
                "world_size": world_size,
            }

            out_path = args.out_dir / f"{args.tag}.json"
            with open(out_path, "w") as f:
                json.dump(result, f, indent=2)

            print("\n" + "=" * 72, flush=True)
            print(f"RESULT: tag={args.tag} config={args.config}", flush=True)
            print(f"  MEDIAN tok/s    : {median_toks:,.0f}", flush=True)
            print(f"  median step     : {median_dt*1000:.1f} ms", flush=True)
            print(f"  p05/p95 step    : {p05_dt*1000:.1f} / {p95_dt*1000:.1f} ms", flush=True)
            print(f"  peak mem        : {peak_mem_gb:.1f} GB", flush=True)
            print(f"  loss first→last : {first_loss:.4f} → {last_loss:.4f}", flush=True)
            print(f"  saved to        : {out_path}", flush=True)
            print("=" * 72, flush=True)

    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
