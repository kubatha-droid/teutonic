#!/usr/bin/env python3
"""
Checkpoint averaging utility (local SWA / weight averaging).
fp32 accumulation + bf16 output.

Reads N safetensors checkpoints, computes arithmetic mean of all parameters
element-wise, writes the result as a new safetensors file.

Constraints:
  - All input ckpts must have identical key sets and tensor shapes
  - All input ckpts SHOULD be from the same LR regime (caller's responsibility):
    don't mix warmup/stable/cooldown
  - Output is bf16 to match training and validator math
"""
import argparse
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", nargs="+", required=True,
                    help="Two or more safetensors paths to average")
    ap.add_argument("--output", required=True,
                    help="Output safetensors path")
    ap.add_argument("--device", default="cpu",
                    help="Device for accumulation (cpu safe; cuda faster)")
    args = ap.parse_args()

    if len(args.inputs) < 2:
        sys.exit("ERROR: need at least 2 input ckpts to average")
    for p in args.inputs:
        if not Path(p).exists():
            sys.exit(f"ERROR: input not found: {p}")
    out_path = Path(args.output)
    if out_path.exists():
        sys.exit(f"ERROR: output already exists, refusing to overwrite: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = len(args.inputs)
    print(f"averaging {n} ckpts -> {out_path}")
    for i, p in enumerate(args.inputs):
        print(f"  [{i+1}/{n}] {p}")

    print(f"loading [1/{n}] {args.inputs[0]}")
    accum = load_file(args.inputs[0], device=args.device)
    base_keys = set(accum.keys())
    accum = {k: v.to(dtype=torch.float32) for k, v in accum.items()}

    for i in range(1, n):
        path = args.inputs[i]
        print(f"loading [{i+1}/{n}] {path}")
        sd = load_file(path, device=args.device)
        if set(sd.keys()) != base_keys:
            missing = base_keys - set(sd.keys())
            extra = set(sd.keys()) - base_keys
            sys.exit(f"ERROR: key mismatch in {path}\n  missing: {missing}\n  extra: {extra}")
        for k in base_keys:
            if sd[k].shape != accum[k].shape:
                sys.exit(f"ERROR: shape mismatch on key '{k}' in {path}: "
                         f"base={accum[k].shape} this={sd[k].shape}")
            accum[k] += sd[k].to(dtype=torch.float32)
        del sd

    print("computing mean and casting to bf16")
    out_sd = {k: (v / n).to(dtype=torch.bfloat16).contiguous()
              for k, v in accum.items()}

    total_params = sum(v.numel() for v in out_sd.values())
    dtypes = {str(v.dtype) for v in out_sd.values()}
    print(f"total params: {total_params:,}")
    print(f"dtypes: {dtypes}")

    print(f"writing {out_path}")
    save_file(out_sd, str(out_path))
    print(f"done. size: {out_path.stat().st_size / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
