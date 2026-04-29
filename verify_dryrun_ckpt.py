#!/usr/bin/env python3
"""Post-dry-run checkpoint structural verification.

Runs on rank 0 with no DDP init. Checks that the ckpt written during the
dry-run contains every field the real 3B run will need on resume, with the
expected shapes and types. Not a full bit-for-bit logits parity — that
would require a second DDP launch — but catches missing-key / wrong-type /
None-instead-of-populated bugs cheaply.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

OUT_DIR = Path("/root/teutonic/distill_v1/dryrun")


def main() -> int:
    latest_p = OUT_DIR / "latest.json"
    assert latest_p.exists(), f"no latest.json at {latest_p}"
    meta = json.loads(latest_p.read_text())
    ckpt_p = OUT_DIR / meta["path"] / "state.pt"
    assert ckpt_p.exists(), f"ckpt missing at {ckpt_p}"
    print(f"latest full ckpt: {ckpt_p}  step={meta['step']}")

    # Load ckpt dict (not the model — just the metadata + state tensors).
    ckpt = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)

    required = {
        "step":            int,
        "tokens_consumed": int,
        "base_seed":       int,
        "model":           dict,
        "optimizer":       dict,
        "scheduler_step":  int,
        "loader":          dict,
        "all_rng":         list,
        "world_size":      int,
        "ema":             dict,   # NEW: distill-v1 must populate this
    }
    ok = True
    for k, expected in required.items():
        v = ckpt.get(k)
        if v is None:
            print(f"  MISSING or None: {k}"); ok = False
            continue
        if not isinstance(v, expected):
            print(f"  WRONG TYPE: {k}  got={type(v).__name__} want={expected.__name__}"); ok = False
            continue

    # Key counts for the big dicts.
    n_model = len(ckpt["model"])
    n_ema = len(ckpt["ema"]) if isinstance(ckpt.get("ema"), dict) else 0
    n_opt = len(ckpt["optimizer"].get("state", {})) if isinstance(ckpt.get("optimizer"), dict) else 0
    print(f"  model tensors:      {n_model}")
    print(f"  ema tensors:        {n_ema}")
    print(f"  optimizer states:   {n_opt}")
    print(f"  world_size:         {ckpt['world_size']}")
    print(f"  tokens_consumed:    {ckpt['tokens_consumed']:,}")
    print(f"  base_seed:          {ckpt['base_seed']}")
    print(f"  step:               {ckpt['step']}")
    print(f"  all_rng entries:    {len(ckpt['all_rng'])}")

    # Verify EMA keys match the model's trainable param names.
    if isinstance(ckpt.get("ema"), dict):
        model_keys = set(ckpt["model"].keys())
        ema_keys = set(ckpt["ema"].keys())
        extra_in_ema = ema_keys - model_keys
        if extra_in_ema:
            print(f"  EMA has {len(extra_in_ema)} keys NOT in model state_dict (suspicious)")
            for k in list(extra_in_ema)[:5]:
                print(f"    {k}")
            ok = False
        # EMA should cover most of the model's trainable params. Some buffers
        # (e.g. LayerNorm running stats) aren't trainable and won't be in EMA.
        coverage = len(ema_keys & model_keys) / max(1, n_model)
        print(f"  EMA coverage of model keys: {coverage:.1%}")
        if coverage < 0.8:
            print(f"  EMA coverage too low — possible missing-params bug")
            ok = False

    # Cross-check against preflight report.
    pf_p = OUT_DIR / "preflight_report.json"
    if pf_p.exists():
        pf = json.loads(pf_p.read_text())
        print("\npreflight_report.json:")
        for k in ("teacher_tag", "teacher_loss_step0", "student_loss_step0",
                  "king_repo", "king_revision"):
            print(f"  {k}: {pf.get(k)}")

    # Cross-check against last trajectory line.
    traj_p = OUT_DIR / "trajectory_fresh-from-king.jsonl"
    if traj_p.exists():
        last = None
        with open(traj_p) as f:
            for line in f:
                last = json.loads(line)
        if last:
            print(f"\nlast trajectory step:   {last.get('step')}")
            print(f"last trajectory loss:   {last.get('loss'):.4f}")
            print(f"last trajectory tokens: {last.get('tokens'):,}")
            if last.get("tokens") != ckpt["tokens_consumed"] and abs(last.get("tokens", 0) - ckpt["tokens_consumed"]) > 1:
                # Note: a final-on-exit ckpt can be a step AFTER the last trajectory
                # line if training exited mid-step. Accept within 2 steps of delta.
                print(f"  WARN: ckpt.tokens_consumed != last trajectory tokens (delta OK if small)")

    print("\nRESULT:", "OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
