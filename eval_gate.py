"""Two-tier eval gate for Teutonic-VIII (Step 16b).

Tier 1 — fast screening. Asserts the artifact has passed sanitization
(submit_trained.assert_upload_safe), then computes challenger NLL on a
small N (default 256 windows). Reject NaN'd / catastrophic checkpoints
before burning full-eval compute.

Tier 2 — full validator-math paired bootstrap LCB. Replicates the
validator's run_bootstrap_test exactly. Per the audit:

    Validator           Source citation             Verdict
    ----------------    -------------------------   ----------------
    Window length       eval_torch.py:1086 (param)  matches: 2048 default
    Sample count        validator.py:41             LOCKED N=10000 (validator EVAL_N=10000).
                                                    Eval-runner caller MUST pass token_batches with
                                                    N == LOCKED_VALIDATOR_EVAL_N to match validator's
                                                    online LCB byte-for-byte. Passing 20K would yield
                                                    tighter offline LCB than validator's, causing
                                                    false-positive candidate qualifications. tier2_
                                                    full_eval logs a warning when N differs.
    Sampling            eval_torch.py:1102-1108     matches: blake2b(seed_str, 8) -> PCG64 -> choice(N, no replace)
    BOS handling        eval_torch.py:438-475       matches: NO BOS prepend (labels = input_ids[:, i+1:end+1])
    Softmax precision   eval_torch.py:422,464,468   DIVERGENCE: validator computes in bf16 (no .float() upcast).
                                                    Eval gate replicates exactly — bf16 forward + bf16 cross_entropy.
                                                    User's spec said "expected fp32"; the source disagrees.
    LCB formula         eval_torch.py:1163-1170     DIVERGENCE: validator uses bootstrap percentile
                                                    (PCG64 with seed^0xB007, 10K resamples, alpha-quantile).
                                                    NOT Wald-style mean - z*std/sqrt(n).
                                                    Eval gate replicates the bootstrap exactly.

Both divergences are validator-side facts; we follow the validator,
not the user's prior expectation. Replicating the validator math is the
load-bearing requirement.

Submit threshold: LCB >= 0.015 (configurable). This is buffer above the
validator's 0.01 cutoff at alpha=0.001 — the buffer absorbs eval-vs-
validator drift (different sample shard, different hardware, different
RNG seed) and reduces false-positive submissions burning hotkeys.

Sanitize-then-eval ordering: eval_gate.run() calls assert_upload_safe
on the staged artifact BEFORE any tier 1 / tier 2 work. A model that
hasn't been through sanitization is unreachable from this entry point
by construction, not by convention.

Memory: V=262144 vocab makes the lm_head transient large (~B*chunk*V*2
bytes at bf16). Validator default LM_HEAD_CHUNK=512, batch_size=16
yields ~4.3 GB peak transient — fits comfortably in B200 budget. The
estimate_peak_lm_head_memory_bytes / assert_chunking_fits_b200 helpers
are tested so a future config change can't accidentally OOM the eval.

Step 16b is inert from train_v1.py's perspective — train_v1.py does not
import this module. The wire-in to coordinator is via the standalone
function run_eval_and_dispatch which the (yet-to-be-written) driver
calls during the EVAL_RUNNING state.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Memory budget — keep the lm_head transient within B200 VRAM
# ---------------------------------------------------------------------------

# B200 has 192 GB raw VRAM; ~178 GB is usable after CUDA / cuDNN reserve.
# At eval time we have BOTH king and challenger weights resident (~32 GB
# combined for Qwen3 8B bf16) plus hidden states and a small overhead
# for activations. Reserve half of usable VRAM for the lm_head transient
# buffer — very conservative; default config (B=16, chunk=512, V=262K)
# uses only 4.3 GB so we have ~20x headroom for accidents.
B200_USABLE_VRAM_BYTES: int = 178 * 1024 ** 3
LM_HEAD_TRANSIENT_BUDGET_BYTES: int = B200_USABLE_VRAM_BYTES // 2  # ~89 GB

# Default vocab for VIII (Gemma-3-1b-it tokenizer retained for Hippius
# v2 corpus reuse; verified 2026-04-30 against unconst/Teutonic-VIII).
VIII_VOCAB_SIZE: int = 262144

# Validator's locked window count for paired-eval. Source: validator.py:41
# `EVAL_N = 10_000`. Eval-runner caller MUST pass token_batches with
# `len(token_batches) == LOCKED_VALIDATOR_EVAL_N` so our offline LCB
# matches the validator's online LCB byte-for-byte. tier2_full_eval emits
# a warning when N differs (does NOT raise; tests legitimately use
# smaller batches for fast unit testing).
LOCKED_VALIDATOR_EVAL_N: int = 10_000


def estimate_peak_lm_head_memory_bytes(
    batch_size: int, chunk_size: int, vocab_size: int,
    *, dtype_bytes: int = 2,
) -> int:
    """Peak transient memory for the chunked lm_head pass.

    The chunked pass materializes [batch, chunk, vocab] logits per
    iteration; this is the dominant allocation at large vocab.
    Hidden-state allocations (always present) are not counted —
    they're bounded by [batch, seq, hidden] which is small relative
    to the lm_head output at V=262K.
    """
    return batch_size * chunk_size * vocab_size * dtype_bytes


def assert_chunking_fits_b200(
    batch_size: int, chunk_size: int, vocab_size: int,
    *, dtype_bytes: int = 2,
    budget: int = LM_HEAD_TRANSIENT_BUDGET_BYTES,
) -> None:
    """Refuse a (batch, chunk, vocab) combination whose lm_head transient
    exceeds the documented B200 budget. Raises AssertionError."""
    peak = estimate_peak_lm_head_memory_bytes(
        batch_size, chunk_size, vocab_size, dtype_bytes=dtype_bytes,
    )
    if peak >= budget:
        raise AssertionError(
            f"lm_head transient peak {peak / 1e9:.2f} GB "
            f"(batch={batch_size}, chunk={chunk_size}, vocab={vocab_size}, "
            f"dtype={dtype_bytes}B) exceeds B200 budget "
            f"{budget / 1e9:.2f} GB — reduce chunk_size or batch_size."
        )


# ---------------------------------------------------------------------------
# Sanitize-then-eval gate
# ---------------------------------------------------------------------------

def assert_post_sanitization(stage_path: str | Path) -> None:
    """Hard gate: refuse to evaluate an artifact that hasn't passed
    submit_trained.assert_upload_safe.

    Invokes the EXACT same gate the submit pipeline uses, so an artifact
    that fails here would also fail at upload time. The eval entrypoint
    must be unreachable for unsanitized models — this is the bug class
    that previously shipped a random lm_head and turned a winning
    candidate into a 12-nat loss.
    """
    from submit_trained import assert_upload_safe
    assert_upload_safe(Path(stage_path))


# ---------------------------------------------------------------------------
# Validator-math LCB (bootstrap percentile — matches eval_torch.py:1163-1170)
# ---------------------------------------------------------------------------

def bootstrap_lcb(
    diffs: list[float] | np.ndarray,
    *,
    alpha: float = 0.001,
    n_bootstrap: int = 10_000,
    seed: int = 0,
) -> tuple[float, float]:
    """Replicate validator's bootstrap-percentile LCB on paired diffs.

    Per eval_torch.py:1163-1170:
        boot_rng = PCG64(seed ^ 0xB007)
        for b in range(n_bootstrap):
            idx = boot_rng.integers(0, len(d), size=len(d))
            boot_means[b] = d[idx].mean()
        lcb = quantile(boot_means, alpha)

    The seed XOR 0xB007 is exactly the validator's bootstrap-rng seed
    derivation; we replicate it byte-for-byte. Caller passes the SAME
    seed they used to derive the eval-window selection (typically
    blake2b(seed_str, 8) -> int).

    Returns (mu_hat, lcb).
    """
    d = np.asarray(diffs, dtype=np.float64)
    if d.size == 0:
        raise ValueError("bootstrap_lcb on empty diffs")
    mu_hat = float(d.mean())
    boot_rng = np.random.Generator(np.random.PCG64(seed ^ 0xB007))
    boot_means = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        idx = boot_rng.integers(0, len(d), size=len(d))
        boot_means[b] = d[idx].mean()
    lcb = float(np.quantile(boot_means, alpha))
    return mu_hat, lcb


def derive_eval_seed(seed_str: str) -> int:
    """Validator's seed derivation (eval_torch.py:1102-1103):
        seed = int.from_bytes(blake2b(seed_str.encode(), digest_size=8).digest(), "little")
    Used both to select eval-window indices and (XOR 0xB007) the bootstrap RNG.
    """
    import hashlib
    return int.from_bytes(
        hashlib.blake2b(seed_str.encode(), digest_size=8).digest(),
        "little",
    )


# ---------------------------------------------------------------------------
# Tier 1 — fast screen (sanitization + cheap-loss check)
# ---------------------------------------------------------------------------

@dataclass
class Tier1Result:
    pass_: bool
    cheap_loss: Optional[float]
    reason: Optional[str]


def tier1_screen(
    challenger_eval,                       # MultiGPUEvaluator-shaped object
    token_batches: list[list[int]],        # already-fetched windows
    *,
    max_loss: float = 10.0,
) -> Tier1Result:
    """Run challenger NLL on `token_batches` and verdict whether the
    artifact is even worth sending to tier 2.

    Reasons tier 1 fails:
      - any window's NLL is non-finite (NaN/Inf) -> "non_finite_loss"
      - mean NLL exceeds max_loss (catastrophic) -> "loss_above_threshold"

    Returns a Tier1Result. The caller threads pass/fail into tier 2
    decision. Tier 1 is a CHEAP early reject — if it passes, the model
    is plausibly trained; if it fails, no point wasting tier 2 GPU.
    """
    losses = challenger_eval.compute_losses(token_batches)
    arr = np.asarray(losses, dtype=np.float64)
    if not np.isfinite(arr).all():
        return Tier1Result(pass_=False, cheap_loss=None, reason="non_finite_loss")
    mean = float(arr.mean())
    if mean >= max_loss:
        return Tier1Result(
            pass_=False,
            cheap_loss=mean,
            reason=f"loss_above_threshold ({mean:.3f} >= {max_loss})",
        )
    return Tier1Result(pass_=True, cheap_loss=mean, reason=None)


# ---------------------------------------------------------------------------
# Tier 2 — full validator-math paired bootstrap
# ---------------------------------------------------------------------------

@dataclass
class Tier2Result:
    nll_mean_king: float
    nll_mean_challenger: float
    mu_hat: float
    lcb: float
    n_samples: int
    decision: str  # "pass" | "fail"
    threshold: float


def tier2_full_eval(
    king_eval,
    challenger_eval,
    token_batches: list[list[int]],
    *,
    seed_str: str,
    alpha: float = 0.001,
    lcb_threshold: float = 0.015,
    n_bootstrap: int = 10_000,
    paired_loss_fn: Optional[Callable] = None,
) -> Tier2Result:
    """Validator-math paired bootstrap.

    Computes per-window paired losses (king vs challenger) on
    `token_batches`, then bootstrap-percentile LCB on the diffs. Decision
    is "pass" iff LCB >= lcb_threshold.

    paired_loss_fn defaults to eval_torch.compute_paired_multi_gpu (the
    validator's exact path: bf16 forward, chunked lm_head, no BOS,
    no fp32 upcast). Tests inject a stub paired_loss_fn returning
    synthetic loss arrays.
    """
    n = len(token_batches)
    if n != LOCKED_VALIDATOR_EVAL_N:
        log.warning(
            "tier2_full_eval: N=%d does not match LOCKED_VALIDATOR_EVAL_N=%d "
            "(validator.py:41 EVAL_N). Offline LCB will diverge from "
            "validator's online LCB. If you are the eval-runner caller in "
            "production, this WILL cause false-positive candidate "
            "qualifications -- pass exactly %d windows.",
            n, LOCKED_VALIDATOR_EVAL_N, LOCKED_VALIDATOR_EVAL_N,
        )

    if paired_loss_fn is None:
        from eval_torch import compute_paired_multi_gpu
        paired_loss_fn = compute_paired_multi_gpu

    king_losses, chall_losses = paired_loss_fn(king_eval, challenger_eval, token_batches)
    diffs = [k - c for k, c in zip(king_losses, chall_losses)]

    seed = derive_eval_seed(seed_str)
    mu_hat, lcb = bootstrap_lcb(
        diffs, alpha=alpha, n_bootstrap=n_bootstrap, seed=seed,
    )
    decision = "pass" if lcb >= lcb_threshold else "fail"
    return Tier2Result(
        nll_mean_king=float(np.mean(king_losses)),
        nll_mean_challenger=float(np.mean(chall_losses)),
        mu_hat=mu_hat,
        lcb=lcb,
        n_samples=len(diffs),
        decision=decision,
        threshold=lcb_threshold,
    )


# ---------------------------------------------------------------------------
# Top-level: sanitize -> tier 1 -> (gate) -> tier 2
# ---------------------------------------------------------------------------

@dataclass
class EvalResult:
    tier1: Tier1Result
    tier2: Optional[Tier2Result]
    overall_pass: bool

    def as_payload(self) -> dict:
        """Flatten to a dict for coordinator dispatch payload."""
        out: dict[str, Any] = {
            "tier1_pass": self.tier1.pass_,
            "tier1_cheap_loss": self.tier1.cheap_loss,
            "tier1_reason": self.tier1.reason,
        }
        if self.tier2 is not None:
            out.update({
                "tier2_decision": self.tier2.decision,
                "tier2_mu_hat": self.tier2.mu_hat,
                "tier2_lcb": self.tier2.lcb,
                "tier2_n_samples": self.tier2.n_samples,
                "tier2_threshold": self.tier2.threshold,
            })
        return out


def run(
    challenger_path: str | Path,
    king_eval,
    challenger_eval,
    token_batches_tier1: list[list[int]],
    token_batches_tier2: list[list[int]],
    *,
    seed_str: str,
    alpha: float = 0.001,
    lcb_threshold: float = 0.015,
    n_bootstrap: int = 10_000,
    tier1_max_loss: float = 10.0,
    paired_loss_fn: Optional[Callable] = None,
) -> EvalResult:
    """Full two-tier eval pipeline.

    Order is enforced:
      1. assert_post_sanitization(challenger_path) — fails closed if the
         staged artifact would not pass submit_trained's upload gate.
         Bug class previously caught: tie_word_embeddings=False from
         iris-999 carryover, which would ship a random lm_head.
      2. Tier 1: cheap-loss screen on `token_batches_tier1` (default
         caller passes 256 windows).
      3. Tier 2: full validator-math paired bootstrap on
         `token_batches_tier2` (default caller passes 20,000 windows).
         Skipped if tier 1 fails — we don't waste GPU on broken models.

    Tier 1 token batches are passed in (not generated here) so the
    caller can reuse the same shard / RNG as tier 2 with a head-truncated
    subset; this removes the need for a separate Tier-1 shard fetch.
    """
    # 1. Sanitization gate — fail closed.
    assert_post_sanitization(challenger_path)

    # 2. Tier 1 — cheap screen.
    t1 = tier1_screen(
        challenger_eval, token_batches_tier1,
        max_loss=tier1_max_loss,
    )
    if not t1.pass_:
        return EvalResult(tier1=t1, tier2=None, overall_pass=False)

    # 3. Tier 2 — full validator-math.
    t2 = tier2_full_eval(
        king_eval, challenger_eval, token_batches_tier2,
        seed_str=seed_str, alpha=alpha,
        lcb_threshold=lcb_threshold, n_bootstrap=n_bootstrap,
        paired_loss_fn=paired_loss_fn,
    )
    return EvalResult(
        tier1=t1, tier2=t2,
        overall_pass=(t2.decision == "pass"),
    )


# ---------------------------------------------------------------------------
# Coordinator wire-in
# ---------------------------------------------------------------------------

def run_eval_and_dispatch(coordinator, *, run_kwargs: dict) -> EvalResult:
    """Run the eval pipeline and dispatch the resulting event to the
    coordinator. Caller must already have the coordinator in EVAL_RUNNING
    (via EVAL_TRIGGER_FIRED then EVAL_STARTED).

    Dispatches:
      - EVAL_PASSED if tier 2 decision is "pass" (overall_pass=True)
      - EVAL_FAILED if tier 1 fails OR tier 2 decision is "fail"
      - EVAL_ERROR  if an exception escapes (sanitization gate failure,
                    network/IO, OOM, etc.); the exception is re-raised
                    after dispatch so the caller can log + recover.

    Coordinator's transition table is unchanged from 16a; this function
    is the EVAL_RUNNING state's "logical handler" — implemented as an
    external runner so the FSM in coordinator.py stays pure.
    """
    from coordinator import Event, State

    if coordinator.state != State.EVAL_RUNNING:
        raise RuntimeError(
            f"run_eval_and_dispatch requires EVAL_RUNNING; got "
            f"{coordinator.state.value!r}. The caller must EVAL_TRIGGER_FIRED "
            f"then EVAL_STARTED before invoking eval_gate."
        )

    try:
        result = run(**run_kwargs)
    except Exception as e:
        coordinator.dispatch(
            Event.EVAL_ERROR,
            error=type(e).__name__,
            message=str(e),
        )
        raise

    payload = result.as_payload()
    if result.overall_pass:
        coordinator.dispatch(Event.EVAL_PASSED, **payload)
    else:
        coordinator.dispatch(Event.EVAL_FAILED, **payload)
    return result
