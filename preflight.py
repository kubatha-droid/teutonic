"""
Preflight for the LR sweep — run this FIRST on 1 GPU before the full sweep.

Verifies:
  1. 3 sweep shards exist, are readable, uint32, >= 2048 tokens
  2. HF auth works and unconst/Teutonic-I loads
  3. Model config matches expected Teutonic schema
  4. One forward+backward step works in bf16 on GPU
  5. SDPA attention is active (not FA2)

Run:
    cd ~/teutonic
    source .venv/bin/activate
    python preflight.py --shards-dir ~/teutonic/shards/sweep
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "unconst/Teutonic-I"
SEQ_LEN = 2048

EXPECTED_CONFIG = {
    "vocab_size": 262144,
    "hidden_size": 1152,
    "num_hidden_layers": 24,
    "num_attention_heads": 4,
    "num_key_value_heads": 1,
    "head_dim": 256,
    "intermediate_size": 6400,
    "model_type": "gemma3_text",
    "max_position_embeddings": 32768,
    "rms_norm_eps": 1e-6,
}


def check_shards(shards_dir: Path) -> None:
    print(f"[1/5] Checking shards in {shards_dir} ...")
    shard_re = re.compile(r"shard_(\d+)\.npy$")
    files = sorted(shards_dir.glob("shard_*.npy"))
    if len(files) < 3:
        print(f"  FAIL: expected >=3 shards, found {len(files)}")
        sys.exit(1)
    print(f"  Found {len(files)} shards")
    for p in files[:3]:
        m = shard_re.search(p.name)
        shard_id = int(m.group(1)) if m else -1
        arr = np.load(p, mmap_mode="r")
        n_tokens = arr.shape[0]
        n_seqs = n_tokens // SEQ_LEN
        print(f"  shard_{shard_id:06d}.npy  dtype={arr.dtype}  "
              f"tokens={n_tokens:,}  seqs={n_seqs:,}")
        if arr.dtype != np.uint32:
            print(f"  WARN: dtype is {arr.dtype}, expected uint32")
        if n_tokens < SEQ_LEN * 100:
            print(f"  FAIL: shard too small ({n_tokens} tokens)")
            sys.exit(1)
    print("  OK")


def check_tokenizer() -> None:
    print("[2/5] Checking tokenizer unsloth/gemma-3-1b-it (gated, needs HF_TOKEN) ...")
    try:
        tok = AutoTokenizer.from_pretrained("unsloth/gemma-3-1b-it")
        print(f"  tokenizer vocab size: {tok.vocab_size}")
        print("  OK")
    except Exception as e:
        print(f"  FAIL: {e}")
        print("  Set HF_TOKEN env var and `huggingface-cli login` if needed.")
        sys.exit(1)


def check_model_config() -> None:
    print(f"[3/5] Loading config for {BASE_MODEL} ...")
    config = AutoConfig.from_pretrained(BASE_MODEL)
    mismatches = []
    for k, expected in EXPECTED_CONFIG.items():
        got = getattr(config, k, None)
        if got != expected:
            mismatches.append((k, expected, got))
    if mismatches:
        print("  FAIL: config mismatches:")
        for k, e, g in mismatches:
            print(f"    {k}: expected {e}, got {g}")
        sys.exit(1)
    print(f"  params expected ~904M, config looks correct")
    print("  OK")


def check_fwd_bwd() -> None:
    print(f"[4/5] Loading {BASE_MODEL} in bf16 on cuda:0 ...")
    config = AutoConfig.from_pretrained(BASE_MODEL)
    config._attn_implementation = "sdpa"
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        config=config,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda:0")
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    # Confirm attention impl
    attn_impl = getattr(model.config, "_attn_implementation", "unknown")
    print(f"  attention impl: {attn_impl}")
    if attn_impl != "sdpa":
        print(f"  FAIL: attention impl is {attn_impl}, expected sdpa")
        sys.exit(1)

    # Tiny batch
    B, T = 2, 512
    input_ids = torch.randint(0, EXPECTED_CONFIG["vocab_size"],
                              (B, T), device="cuda:0", dtype=torch.long)
    out = model(input_ids=input_ids, labels=input_ids)
    print(f"  forward loss: {out.loss.item():.4f}")
    if not torch.isfinite(out.loss):
        print("  FAIL: non-finite loss on initial forward")
        sys.exit(1)
    out.loss.backward()
    # Check at least one grad is populated
    grad_found = False
    for p in model.parameters():
        if p.grad is not None and torch.isfinite(p.grad).all():
            grad_found = True
            break
    if not grad_found:
        print("  FAIL: no finite grads after backward")
        sys.exit(1)
    print("  fwd+bwd OK")
    del model
    torch.cuda.empty_cache()


def check_gpu_inventory() -> None:
    print("[5/5] GPU inventory ...")
    n = torch.cuda.device_count()
    print(f"  Visible GPUs: {n}")
    if n < 8:
        print(f"  WARN: expected 8, only {n} visible")
    for i in range(n):
        props = torch.cuda.get_device_properties(i)
        print(f"  cuda:{i}  {props.name}  "
              f"mem={props.total_memory / 1e9:.1f}GB  "
              f"cc={props.major}.{props.minor}")
    print("  OK")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards-dir", type=Path, required=True)
    args = parser.parse_args()

    check_shards(args.shards_dir)
    check_tokenizer()
    check_model_config()
    check_fwd_bwd()
    check_gpu_inventory()

    print("\nALL CHECKS PASSED. Safe to launch sweep.")


if __name__ == "__main__":
    main()
