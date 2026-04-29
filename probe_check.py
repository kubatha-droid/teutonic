#!/usr/bin/env python3
"""
Trainability-probe CLI for Teutonic-III submissions.

Verbatim port of `trainability_probe` from the pinned validator commit
aa8de38 (`eval_torch.py` lines 407-517). Thresholds, seed, LR, batch,
seq_len MUST match the validator exactly — a local probe with drifted
parameters is not a meaningful gate.

Usage:
    probe_check.py --repo <hf-repo> [--revision <sha>] [--device cuda:0]
    probe_check.py --local <path-to-safetensors> --config-from <hf-repo>
                    [--device cuda:0]

Exits 0 on ok=True, 1 on ok=False or load failure. Prints a single JSON
line to stdout with:
    {ok, reason, loss_before, loss_after, delta, load_time_s,
     probe_time_s, attn_impl, params_b}

Env vars (defaults match the validator):
    TEUTONIC_PROBE_LR              1e-5
    TEUTONIC_PROBE_BATCH           4
    TEUTONIC_PROBE_SEQ_LEN         256
    TEUTONIC_PROBE_LOSS_DELTA_ABS  5.0
    TEUTONIC_PROBE_LOSS_DELTA_REL  2.0
    TEUTONIC_PROBE_SEED            0xC0FFEE (13304814)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from typing import Optional

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM

log = logging.getLogger("probe_check")


# --------------------------------------------------------------------------
# Probe constants — read from env with same defaults as the validator.
# --------------------------------------------------------------------------

PROBE_LR = float(os.environ.get("TEUTONIC_PROBE_LR", "1e-5"))
PROBE_BATCH = int(os.environ.get("TEUTONIC_PROBE_BATCH", "4"))
PROBE_SEQ_LEN = int(os.environ.get("TEUTONIC_PROBE_SEQ_LEN", "256"))
PROBE_LOSS_DELTA_ABS = float(os.environ.get("TEUTONIC_PROBE_LOSS_DELTA_ABS", "5.0"))
PROBE_LOSS_DELTA_REL = float(os.environ.get("TEUTONIC_PROBE_LOSS_DELTA_REL", "2.0"))
PROBE_SEED = int(os.environ.get("TEUTONIC_PROBE_SEED", str(0xC0FFEE)))


def _math_isfinite(x: float) -> bool:
    """bf16-cast-safe isfinite."""
    return x == x and x not in (float("inf"), float("-inf"))


# --------------------------------------------------------------------------
# The probe itself — verbatim port of eval_torch.trainability_probe
# --------------------------------------------------------------------------

def trainability_probe(model: torch.nn.Module) -> dict:
    """Take one SGD step on a random-token batch; return verdict dict.

    Restores all parameters to pre-probe values via a per-param snapshot,
    regardless of success or failure."""
    device = next(model.parameters()).device
    vocab_size = int(getattr(model.config, "vocab_size", 0)) or 32000

    g = torch.Generator(device=device).manual_seed(PROBE_SEED)
    tokens = torch.randint(0, vocab_size, (PROBE_BATCH, PROBE_SEQ_LEN + 1),
                           device=device, generator=g)
    inputs = tokens[:, :-1].contiguous()
    targets = tokens[:, 1:].contiguous()

    snapshot = {n: p.data.clone() for n, p in model.named_parameters()}
    was_training = model.training
    saved_requires_grad = {n: p.requires_grad for n, p in model.named_parameters()}

    def _forward_loss():
        out = model(inputs)
        logits = out.logits if hasattr(out, "logits") else out
        return F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            targets.reshape(-1),
        )

    try:
        model.train()
        for p in model.parameters():
            p.requires_grad_(True)
            if p.grad is not None:
                p.grad = None

        loss_before_t = _forward_loss()
        loss_before = float(loss_before_t.detach())
        if not _math_isfinite(loss_before):
            return {
                "ok": False,
                "reason": f"loss_before_non_finite:{loss_before}",
                "loss_before": loss_before,
                "loss_after": float("nan"),
                "delta": float("nan"),
            }

        loss_before_t.backward()

        with torch.no_grad():
            for p in model.parameters():
                if p.grad is not None:
                    p.data.add_(p.grad, alpha=-PROBE_LR)

        with torch.no_grad():
            loss_after_t = _forward_loss()
        loss_after = float(loss_after_t.detach())
        delta = loss_after - loss_before

        if not _math_isfinite(loss_after):
            return {
                "ok": False,
                "reason": f"loss_after_non_finite:{loss_after}",
                "loss_before": loss_before,
                "loss_after": loss_after,
                "delta": delta,
            }

        # Reject only if BOTH absolute and relative thresholds exceeded.
        explosive = (
            delta > PROBE_LOSS_DELTA_ABS
            and loss_after > PROBE_LOSS_DELTA_REL * max(loss_before, 1e-3)
        )
        if explosive:
            return {
                "ok": False,
                "reason": (f"loss_explosion:before={loss_before:.4f} "
                           f"after={loss_after:.4f} delta={delta:.4f} "
                           f"(thresh abs>{PROBE_LOSS_DELTA_ABS} "
                           f"and after>{PROBE_LOSS_DELTA_REL}x before)"),
                "loss_before": loss_before,
                "loss_after": loss_after,
                "delta": delta,
            }

        return {
            "ok": True,
            "reason": None,
            "loss_before": loss_before,
            "loss_after": loss_after,
            "delta": delta,
        }
    finally:
        with torch.no_grad():
            for n, p in model.named_parameters():
                p.data.copy_(snapshot[n])
                if p.grad is not None:
                    p.grad = None
                p.requires_grad_(saved_requires_grad.get(n, False))
        if not was_training:
            model.eval()
        snapshot.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# --------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------

def _canary_forward(model: torch.nn.Module, device: str) -> None:
    """One small forward pass to surface attn-impl-vs-arch incompatibilities
    (e.g. FA2 head_dim cap) that don't fire at from_pretrained() time."""
    vocab_size = int(getattr(model.config, "vocab_size", 0)) or 32000
    with torch.no_grad():
        inp = torch.randint(0, vocab_size, (1, 8), device=device)
        _ = model(inp)


def _discard_model(model) -> None:
    """Best-effort GPU memory reclaim when a load attempt needs to be retried."""
    try:
        del model
    except Exception:
        pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_model_from_repo(repo: str, device: str, revision: Optional[str] = None
                         ) -> tuple[torch.nn.Module, str]:
    """Load via AutoModelForCausalLM.from_pretrained. Tries FA2 -> SDPA -> eager,
    with a canary forward pass to catch attn kernels that fail on first use
    (e.g. FA2's 256 head_dim cap tripping on Gemma-4). Returns (model, attn_impl)."""
    token = os.environ.get("HF_TOKEN") or None
    last_exc: Optional[BaseException] = None
    for attn_impl in ("flash_attention_2", "sdpa", "eager"):
        model = None
        try:
            model = AutoModelForCausalLM.from_pretrained(
                repo,
                torch_dtype=torch.bfloat16,
                device_map={"": device},
                attn_implementation=attn_impl,
                token=token,
                revision=revision or None,
                use_safetensors=True,
            )
            _canary_forward(model, device)
            log.info("loaded %s via attn_implementation=%s (canary ok)", repo, attn_impl)
            return model, attn_impl
        except Exception as e:
            last_exc = e
            log.warning("attn %s failed (%s), trying next", attn_impl, e)
            _discard_model(model)
    raise RuntimeError(
        f"could not load {repo} with any attention implementation"
    ) from last_exc


def load_model_from_local(safetensors_path: str, config_from: str, device: str,
                          revision: Optional[str] = None,
                          ) -> tuple[torch.nn.Module, str, dict]:
    """Load a .safetensors into a freshly-instantiated model using config_from's config.

    Returns (model, attn_impl, load_info) where load_info has
    {missing_keys, unexpected_keys}. Tries FA2 -> SDPA -> eager."""
    token = os.environ.get("HF_TOKEN") or None
    cfg = AutoConfig.from_pretrained(config_from, token=token, revision=revision or None)

    last_exc: Optional[BaseException] = None
    for attn_impl in ("flash_attention_2", "sdpa", "eager"):
        model = None
        try:
            cfg_copy = cfg.__class__.from_dict(cfg.to_dict())  # don't mutate cfg
            cfg_copy.attn_implementation = attn_impl
            model = AutoModelForCausalLM.from_config(cfg_copy, torch_dtype=torch.bfloat16)
            sd = load_file(safetensors_path, device="cpu")
            result = model.load_state_dict(sd, strict=False)
            missing = list(result.missing_keys)
            unexpected = list(result.unexpected_keys)
            if missing:
                log.warning("load_state_dict: %d missing keys (sample: %s)",
                            len(missing), missing[:3])
            if unexpected:
                log.warning("load_state_dict: %d unexpected keys (sample: %s)",
                            len(unexpected), unexpected[:3])
            model.to(device)
            _canary_forward(model, device)
            log.info("loaded local %s via attn_implementation=%s (canary ok)",
                     safetensors_path, attn_impl)
            return model, attn_impl, {"missing_keys": missing,
                                      "unexpected_keys": unexpected}
        except Exception as e:
            last_exc = e
            log.warning("attn %s failed on local load (%s), trying next", attn_impl, e)
            _discard_model(model)
    raise RuntimeError(
        f"could not load local {safetensors_path} with any attention implementation"
    ) from last_exc


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,  # keep stdout clean for JSON
    )
    p = argparse.ArgumentParser(description="Teutonic-III trainability probe")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--repo", help="HF repo id, e.g. unconst/Teutonic-III")
    src.add_argument("--local", help="path to a .safetensors file")
    p.add_argument("--config-from",
                   help="HF repo id to pull config from (required with --local)")
    p.add_argument("--revision", default=None)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    if args.local and not args.config_from:
        p.error("--local requires --config-from")

    t_load_0 = time.time()
    try:
        if args.repo:
            model, attn_impl = load_model_from_repo(args.repo, args.device, args.revision)
            load_info: dict = {}
        else:
            model, attn_impl, load_info = load_model_from_local(
                args.local, args.config_from, args.device, args.revision,
            )
    except Exception as e:
        sys.stderr.write(f"FATAL: model load failed: {e}\n")
        print(json.dumps({
            "ok": False,
            "reason": f"load_failed:{type(e).__name__}:{e}",
            "loss_before": float("nan"),
            "loss_after": float("nan"),
            "delta": float("nan"),
            "load_time_s": time.time() - t_load_0,
            "probe_time_s": 0.0,
            "attn_impl": None,
            "params_b": 0.0,
        }))
        return 1
    load_time_s = time.time() - t_load_0

    params_b = sum(p.numel() for p in model.parameters()) / 1e9
    log.info("loaded model: %.2fB params, attn_impl=%s, load_time=%.1fs",
             params_b, attn_impl, load_time_s)

    t_probe_0 = time.time()
    result = trainability_probe(model)
    probe_time_s = time.time() - t_probe_0

    out = {
        "ok": bool(result["ok"]),
        "reason": result["reason"],
        "loss_before": float(result["loss_before"]),
        "loss_after": float(result["loss_after"]),
        "delta": float(result["delta"]),
        "load_time_s": round(load_time_s, 3),
        "probe_time_s": round(probe_time_s, 3),
        "attn_impl": attn_impl,
        "params_b": round(params_b, 3),
    }
    if load_info:
        out["missing_keys_count"] = len(load_info.get("missing_keys", []))
        out["unexpected_keys_count"] = len(load_info.get("unexpected_keys", []))
    print(json.dumps(out))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
