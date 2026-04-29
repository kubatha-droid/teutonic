"""
Teutonic SN3 — Tier 1 throughput benchmark on 8x B200.

Goal: measure actual tok/s with the full Tier 1 stack applied, to decide
whether to commit to it for the main 150B run. No real training output,
no checkpointing, no streaming — just a fair tok/s number.

Tier 1 stack:
  - Liger Kernel (RoPE, RMSNorm, GEGLU, fused_linear_cross_entropy=True)
  - SDPA attention (NOT FA2 — Gemma3 SWA backward is broken on FA2)
  - Activation checkpointing OFF (Liger fused CE removes logits-tensor memory)
  - FSDP SHARD_GRAD_OP (not FULL_SHARD — 904M model fits easily)
  - no_sync() on first (GRAD_ACCUM - 1) microsteps
  - TF32 flags

Optimizer config matches main-run plan:
  - AdamW fused=False, betas=(0.9, 0.95), wd=0.1
  - grad_clip=1.0, bf16 params, fp32 grad reduction
  - LR=1e-4 (sweep winner), linear warmup 100 steps (not timed anyway)

Run:
    cd ~/teutonic && source .venv/bin/activate
    torchrun --standalone --nproc_per_node=8 bench_tier1.py \\
        --shard ~/teutonic/shards/sweep/shard_000333.npy
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy, BackwardPrefetch
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

# Apply Liger patches BEFORE importing/loading the model (Liger docs are explicit on this)
from liger_kernel.transformers import apply_liger_kernel_to_gemma3_text
apply_liger_kernel_to_gemma3_text(
    rope=True,
    rms_norm=True,
    geglu=True,
    cross_entropy=False,
    fused_linear_cross_entropy=False,  # auto-patch broken on transformers 5.x; we install it manually below
)
# Manual fused linear CE (replaces broken monkey-patch on transformers 5.x).
# Computes loss directly from (hidden_states, lm_head.weight, labels) without
# materializing the [B, T, V=262144] logits tensor.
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
    """
    Replacement forward for Gemma3ForCausalLM that uses Liger fused linear CE
    when labels are provided, avoiding materialization of the [B, T, V] logits.

    Returns CausalLMOutputWithPast (same type as stock forward) so FSDP's
    output-inspection hooks work correctly.

    Falls back to standard behavior (logits+CE) when labels is None.
    """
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
    hidden_states = outputs[0]  # [B, T, H]

    if labels is not None:
        # Next-token prediction shift
        shift_hidden = hidden_states[..., :-1, :].contiguous()  # [B, T-1, H]
        shift_labels = labels[..., 1:].contiguous()             # [B, T-1]
        # Flatten to [N, H] and [N]
        H = shift_hidden.size(-1)
        flat_hidden = shift_hidden.view(-1, H)
        flat_labels = shift_labels.view(-1)
        # Liger fused CE: never materializes full logits
        loss_fn = LigerFusedLinearCrossEntropyLoss()
        loss = loss_fn(self.lm_head.weight, flat_hidden, flat_labels)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=None,
            past_key_values=outputs.past_key_values if hasattr(outputs, "past_key_values") else None,
            hidden_states=outputs.hidden_states if output_hidden_states else None,
            attentions=outputs.attentions if output_attentions else None,
        )

    # labels=None path: standard logits (used for eval/inference)
    logits = self.lm_head(hidden_states)
    return CausalLMOutputWithPast(
        loss=None,
        logits=logits,
        past_key_values=outputs.past_key_values if hasattr(outputs, "past_key_values") else None,
        hidden_states=outputs.hidden_states if output_hidden_states else None,
        attentions=outputs.attentions if output_attentions else None,
    )


# Install the manual patch
Gemma3ForCausalLM.forward = _liger_causal_forward


from transformers import AutoConfig, AutoModelForCausalLM  # noqa: E402

# --------------------------------------------------------------------------
# Config (matches main-run plan)
# --------------------------------------------------------------------------
BASE_MODEL = "unconst/Teutonic-I"
SEQ_LEN = 2048
PER_GPU_BATCH = 16
GRAD_ACCUM = 4
LR = 1e-4
WARMUP_STEPS = 50     # untimed — lets Liger JIT, FSDP settle
TIMED_STEPS = 150
TOTAL_STEPS = WARMUP_STEPS + TIMED_STEPS
LOG_EVERY = 25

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


def build_model(local_rank: int, rank: int) -> FSDP:
    rank0(f"[model] loading {BASE_MODEL} (Liger patches already applied)", rank)
    config = AutoConfig.from_pretrained(BASE_MODEL)
    config._attn_implementation = "sdpa"

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        config=config,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    # No activation checkpointing — Liger's fused_linear_cross_entropy
    # removes the 17GB logits tensor that was forcing it.

    decoder_layer_cls = None
    for module in model.modules():
        if "DecoderLayer" in module.__class__.__name__:
            decoder_layer_cls = module.__class__
            break
    if decoder_layer_cls is None:
        raise RuntimeError("Could not find DecoderLayer class in model")
    rank0(f"[model] wrap on {decoder_layer_cls.__name__}", rank)

    wrap_policy = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={decoder_layer_cls},
    )
    mp_policy = MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        buffer_dtype=torch.bfloat16,
    )

    fsdp_model = FSDP(
        model,
        sharding_strategy=ShardingStrategy.SHARD_GRAD_OP,  # not FULL_SHARD
        auto_wrap_policy=wrap_policy,
        mixed_precision=mp_policy,
        backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
        device_id=torch.cuda.current_device(),
        use_orig_params=True,
        sync_module_states=True,
    )
    rank0("[model] FSDP wrapped with SHARD_GRAD_OP + BACKWARD_PRE", rank)
    # Verify the manual Liger fused-CE patch is installed
    inner_fwd = fsdp_model.module.forward.__func__.__qualname__ if hasattr(fsdp_model.module.forward, "__func__") else str(fsdp_model.module.forward)
    rank0(f"[model] inner forward: {inner_fwd} (expect _liger_causal_forward)", rank)
    return fsdp_model


def load_batches(shard_path: Path, rank: int, world_size: int,
                 n_steps: int) -> torch.Tensor:
    """
    Pre-load enough sequences for n_steps * GRAD_ACCUM microbatches for this rank,
    return as a single tensor on CPU (pinned). Avoids any I/O in the timed loop.
    """
    arr = np.load(shard_path, mmap_mode="r")
    n_seqs_total = arr.shape[0] // SEQ_LEN
    arr2d = arr[: n_seqs_total * SEQ_LEN].reshape(n_seqs_total, SEQ_LEN)

    seqs_needed_per_rank = n_steps * GRAD_ACCUM * PER_GPU_BATCH
    seqs_needed_global = seqs_needed_per_rank * world_size
    if seqs_needed_global > n_seqs_total:
        raise RuntimeError(
            f"Shard has only {n_seqs_total} seqs, need {seqs_needed_global} global"
        )

    # Deterministic permutation
    rng = np.random.default_rng(seed=12345)
    perm = rng.permutation(n_seqs_total)[:seqs_needed_global]

    # Take this rank's slice, striding every world_size-th sequence
    my_indices = perm[rank::world_size][:seqs_needed_per_rank]
    batch_np = np.asarray(arr2d[my_indices], dtype=np.int64)
    return torch.from_numpy(batch_np).pin_memory()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=Path, required=True,
                        help="Path to a single .npy shard to read from")
    args = parser.parse_args()

    # TF32 + matmul precision (free perf, mentioned in 127K benchmark)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    rank, local_rank, world_size = setup_dist()
    try:
        tokens_per_step = PER_GPU_BATCH * GRAD_ACCUM * world_size * SEQ_LEN
        rank0("=" * 70, rank)
        rank0("Tier 1 throughput benchmark", rank)
        rank0(f"  world_size         : {world_size}", rank)
        rank0(f"  per_gpu_batch      : {PER_GPU_BATCH}", rank)
        rank0(f"  grad_accum         : {GRAD_ACCUM}", rank)
        rank0(f"  seq_len            : {SEQ_LEN}", rank)
        rank0(f"  tokens/opt-step    : {tokens_per_step:,}", rank)
        rank0(f"  warmup/timed steps : {WARMUP_STEPS} / {TIMED_STEPS}", rank)
        rank0(f"  lr                 : {LR:.2e}", rank)
        rank0(f"  stack              : Liger+SDPA+SHARD_GRAD_OP+no_sync+TF32+ckpt_off", rank)
        rank0("=" * 70, rank)

        # Preload all data once — zero I/O in the timed loop
        rank0("[data] preloading sequences...", rank)
        batch_store = load_batches(args.shard, rank, world_size, TOTAL_STEPS)
        # Shape: [TOTAL_STEPS * GRAD_ACCUM * PER_GPU_BATCH, SEQ_LEN]
        batch_store = batch_store.view(
            TOTAL_STEPS, GRAD_ACCUM, PER_GPU_BATCH, SEQ_LEN
        )
        rank0(f"[data] loaded shape {tuple(batch_store.shape)} on rank {rank}", rank)

        # Build model + optimizer
        model = build_model(local_rank, rank)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LR,
            betas=ADAM_BETAS,
            eps=1e-8,
            weight_decay=WEIGHT_DECAY,
            fused=False,   # gotcha #2
        )

        # Warmup + timed loop
        step_times: list[float] = []
        rank0("\n[loop] starting (warmup steps are untimed)", rank)

        for step in range(TOTAL_STEPS):
            # Warmup LR schedule (linear 0 -> LR over WARMUP_STEPS)
            cur_lr = LR * (step + 1) / WARMUP_STEPS if step < WARMUP_STEPS else LR
            for g in optimizer.param_groups:
                g["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0

            torch.cuda.synchronize()
            step_start = time.perf_counter()

            # Grad accumulation with no_sync on all but the last microstep
            for accum_i in range(GRAD_ACCUM):
                is_last = (accum_i == GRAD_ACCUM - 1)
                ctx = model.no_sync() if not is_last else contextlib.nullcontext()
                with ctx:
                    batch = batch_store[step, accum_i].to(
                        local_rank, non_blocking=True
                    )
                    out = model(input_ids=batch, labels=batch)
                    loss = out.loss / GRAD_ACCUM
                    loss.backward()
                    step_loss += loss.detach().float().item() * GRAD_ACCUM

            # Clip + step
            model.clip_grad_norm_(GRAD_CLIP)
            optimizer.step()

            torch.cuda.synchronize()
            step_end = time.perf_counter()
            step_wall = step_end - step_start

            if step >= WARMUP_STEPS:
                step_times.append(step_wall)

            if rank == 0 and (step < 5 or step % LOG_EVERY == 0 or step == TOTAL_STEPS - 1):
                phase = "warmup" if step < WARMUP_STEPS else "timed "
                inst_tok_s = tokens_per_step / step_wall
                avg_loss_local = step_loss / GRAD_ACCUM
                # Reduce loss for display
                loss_t = torch.tensor(avg_loss_local, device=local_rank)
                # Don't all-reduce in timed loop except when logging (still fine — already synced)
                print(
                    f"[{phase}] step {step:3d}/{TOTAL_STEPS}  "
                    f"loss={avg_loss_local:.4f}  "
                    f"dt={step_wall:.3f}s  tok/s={inst_tok_s:,.0f}  "
                    f"lr={cur_lr:.2e}",
                    flush=True,
                )

        # Stats
        if rank == 0:
            times = np.array(step_times)
            median_dt = float(np.median(times))
            p05_dt = float(np.percentile(times, 5))
            p95_dt = float(np.percentile(times, 95))
            mean_dt = float(np.mean(times))

            median_toks = tokens_per_step / median_dt
            p05_toks = tokens_per_step / p95_dt   # slow step -> low tok/s
            p95_toks = tokens_per_step / p05_dt   # fast step -> high tok/s
            mean_toks = tokens_per_step / mean_dt

            peak_mem_gb = torch.cuda.max_memory_allocated() / 1e9

            print("\n" + "=" * 70, flush=True)
            print("RESULTS  (timed steps only)", flush=True)
            print("=" * 70, flush=True)
            print(f"  timed steps           : {len(times)}", flush=True)
            print(f"  median step time      : {median_dt*1000:.1f} ms", flush=True)
            print(f"  mean step time        : {mean_dt*1000:.1f} ms", flush=True)
            print(f"  p05 step time         : {p05_dt*1000:.1f} ms", flush=True)
            print(f"  p95 step time         : {p95_dt*1000:.1f} ms", flush=True)
            print(f"  tokens/step           : {tokens_per_step:,}", flush=True)
            print(f"  MEDIAN tok/s          : {median_toks:,.0f}", flush=True)
            print(f"  mean   tok/s          : {mean_toks:,.0f}", flush=True)
            print(f"  p05 (slow) tok/s      : {p05_toks:,.0f}", flush=True)
            print(f"  p95 (fast) tok/s      : {p95_toks:,.0f}", flush=True)
            print(f"  peak GPU mem (rank 0) : {peak_mem_gb:.1f} GB", flush=True)
            print("=" * 70, flush=True)

            # Verdict
            if median_toks >= 550_000:
                print(f"VERDICT: TIER 1 VALIDATED ({median_toks/1000:.0f}K tok/s ≥ 550K target)", flush=True)
            elif median_toks >= 450_000:
                print(f"VERDICT: TIER 1 PARTIAL ({median_toks/1000:.0f}K tok/s, below 550K target)", flush=True)
            else:
                print(f"VERDICT: TIER 1 UNDERPERFORMING ({median_toks/1000:.0f}K tok/s, below 450K)", flush=True)

    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
