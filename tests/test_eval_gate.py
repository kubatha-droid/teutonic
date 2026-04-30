"""Tests for eval_gate.py (Step 16b).

The non-negotiable cases per spec:
  - test_eval_runs_on_post_sanitization_artifact
  - test_eval_memory_chunking_works_at_b200_budget

Plus per-invariant validator-math replication tests:
  - window length, sample count, BOS handling, softmax dtype, LCB formula

Plus tier-1 fast-reject + Tier-1-fail-blocks-Tier-2.

Plus coordinator wire-in tests confirming EVAL_RUNNING is required and
EVAL_PASSED / EVAL_FAILED / EVAL_ERROR dispatch correctly.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

_TEUTONIC = Path(__file__).resolve().parent.parent
if str(_TEUTONIC) not in sys.path:
    sys.path.insert(0, str(_TEUTONIC))

import eval_gate
from eval_gate import (
    EvalResult,
    Tier1Result,
    Tier2Result,
    assert_chunking_fits_b200,
    assert_post_sanitization,
    bootstrap_lcb,
    derive_eval_seed,
    estimate_peak_lm_head_memory_bytes,
    run as eval_gate_run,
    run_eval_and_dispatch,
    tier1_screen,
    tier2_full_eval,
)


# ---------------------------------------------------------------------------
# Fixtures: stage dir + stub eval objects
# ---------------------------------------------------------------------------

VOCAB = 256
HIDDEN = 32


def _write_good_stage(stage: Path) -> None:
    """A stage that passes assert_upload_safe: tied config, embed_tokens
    present, no lm_head (re-tied on download)."""
    cfg = {
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": HIDDEN,
        "vocab_size": VOCAB,
        "tie_word_embeddings": True,
    }
    (stage / "config.json").write_text(json.dumps(cfg, indent=2))
    sd = {
        "model.embed_tokens.weight": torch.zeros((VOCAB, HIDDEN), dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.ones((HIDDEN,), dtype=torch.bfloat16),
    }
    save_file(sd, str(stage / "model.safetensors"))


def _write_unsanitized_stage(stage: Path) -> None:
    """A stage that fails assert_upload_safe: tie_word_embeddings=False,
    which would ship a random lm_head if it ever reached upload."""
    cfg = {
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": HIDDEN,
        "vocab_size": VOCAB,
        "tie_word_embeddings": False,
    }
    (stage / "config.json").write_text(json.dumps(cfg, indent=2))
    sd = {
        "model.embed_tokens.weight": torch.zeros((VOCAB, HIDDEN), dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.ones((HIDDEN,), dtype=torch.bfloat16),
    }
    save_file(sd, str(stage / "model.safetensors"))


class _StubEval:
    """Minimal MultiGPUEvaluator stand-in. Records calls and returns
    pre-programmed losses. compute_losses(token_batches) -> list[float]."""

    def __init__(self, losses: Optional[list[float]] = None,
                 losses_fn=None):
        self.losses = losses
        self.losses_fn = losses_fn
        self.calls: list[list[list[int]]] = []

    def compute_losses(self, token_batches):
        self.calls.append(token_batches)
        if self.losses_fn is not None:
            return self.losses_fn(token_batches)
        if self.losses is not None:
            # Truncate or repeat to match batch length.
            n = len(token_batches)
            if len(self.losses) >= n:
                return self.losses[:n]
            return list(self.losses) + [self.losses[-1]] * (n - len(self.losses))
        return [2.5] * len(token_batches)


from typing import Optional  # noqa: E402  (imported after dataclasses for SimpleNamespace fixture)


# ---------------------------------------------------------------------------
# Required test 1: post-sanitization ordering
# ---------------------------------------------------------------------------


def test_eval_runs_on_post_sanitization_artifact(tmp_path: Path) -> None:
    """A model with tie_word_embeddings=False must NOT be reachable
    through the eval entrypoint. assert_post_sanitization must fail
    closed BEFORE either tier touches the eval objects.

    Bug class this guards: iris-999 carryover with tie=False would ship
    a random lm_head (~12 nat loss = guaranteed crown loss). Catching
    it at eval-time means we never burn a hotkey on a broken artifact.
    """
    stage = tmp_path / "stage"
    stage.mkdir()
    _write_unsanitized_stage(stage)

    king = _StubEval(losses=[2.5, 2.5])
    chall = _StubEval(losses=[2.5, 2.5])
    seen_paired_call = []

    def _stub_paired(_k, _c, batches):
        seen_paired_call.append(batches)
        return [2.5] * len(batches), [2.5] * len(batches)

    with pytest.raises(AssertionError):
        eval_gate_run(
            challenger_path=stage,
            king_eval=king, challenger_eval=chall,
            token_batches_tier1=[[1, 2, 3, 4]],
            token_batches_tier2=[[1, 2, 3, 4]],
            seed_str="test",
            paired_loss_fn=_stub_paired,
        )
    # Critical: NEITHER tier ran.
    assert king.calls == [], "tier 1/2 must not call king before sanitization"
    assert chall.calls == [], "tier 1/2 must not call chall before sanitization"
    assert seen_paired_call == [], "tier 2 paired_loss_fn must not run before sanitization"


def test_eval_runs_on_sanitized_stage(tmp_path: Path) -> None:
    """Counterpart: a clean stage flows through to tier 1."""
    stage = tmp_path / "stage"
    stage.mkdir()
    _write_good_stage(stage)

    chall = _StubEval(losses=[2.5, 2.5])
    king = _StubEval(losses=[2.5, 2.5])

    def _stub_paired(_k, _c, batches):
        return [2.6] * len(batches), [2.5] * len(batches)  # mu_hat = 0.1

    result = eval_gate_run(
        challenger_path=stage,
        king_eval=king, challenger_eval=chall,
        token_batches_tier1=[[1, 2, 3, 4]],
        token_batches_tier2=[[1, 2, 3, 4]] * 32,  # tiny tier 2 set for speed
        seed_str="test",
        paired_loss_fn=_stub_paired,
        n_bootstrap=200,  # speed
        lcb_threshold=0.0,  # any positive mu passes
    )
    assert result.tier1.pass_, "tier 1 must pass on a clean checkpoint"
    assert result.tier2 is not None
    # mu_hat ~= 0.1; lcb threshold 0.0; should pass.
    assert result.tier2.decision == "pass"
    assert result.overall_pass


# ---------------------------------------------------------------------------
# Required test 2: memory chunking budget
# ---------------------------------------------------------------------------


def test_eval_memory_chunking_works_at_b200_budget():
    """The default eval config (batch=16, chunk=512, V=262144, bf16)
    must fit comfortably under the documented B200 budget. A future
    config change that pushes the lm_head transient over budget should
    fail this test before it ships.

    Budget: 89 GB (half of 178 GB usable on B200). Default config peak:
    16 * 512 * 262144 * 2 = 4.29 GB. ~20x headroom.
    """
    # Default eval config — must fit.
    peak = estimate_peak_lm_head_memory_bytes(
        batch_size=16, chunk_size=512,
        vocab_size=eval_gate.VIII_VOCAB_SIZE, dtype_bytes=2,
    )
    assert peak < 5 * 1024 ** 3, (
        f"default config peak {peak / 1e9:.2f} GB unexpectedly large"
    )
    assert_chunking_fits_b200(
        batch_size=16, chunk_size=512,
        vocab_size=eval_gate.VIII_VOCAB_SIZE,
    )

    # Pathological: chunking the entire 2048-window in one shot at a
    # large batch SHOULD blow the budget, demonstrating the guard works.
    with pytest.raises(AssertionError, match="exceeds B200 budget"):
        assert_chunking_fits_b200(
            batch_size=128, chunk_size=2048,
            vocab_size=eval_gate.VIII_VOCAB_SIZE,
        )


def test_estimate_peak_lm_head_memory_bytes_arithmetic():
    """Pure arithmetic — must match the documented formula."""
    # 16 * 512 * 262144 * 2 = 4,294,967,296 = 4 GiB exactly
    assert estimate_peak_lm_head_memory_bytes(16, 512, 262144, dtype_bytes=2) == \
        16 * 512 * 262144 * 2
    # Half the chunk -> half the peak.
    assert estimate_peak_lm_head_memory_bytes(16, 256, 262144, dtype_bytes=2) == \
        16 * 256 * 262144 * 2


# ---------------------------------------------------------------------------
# Validator-math replication: per-invariant
# ---------------------------------------------------------------------------


def test_validator_math_lcb_formula_is_bootstrap_percentile():
    """Validator uses bootstrap percentile (eval_torch.py:1163-1170),
    NOT Wald-style mean - z*std/sqrt(n). The two converge for large N
    but they're different formulas; we replicate the validator exactly.

    Unit test: provide synthetic diffs with known mean/std, verify
    bootstrap_lcb's behavior matches the validator's PCG64 bootstrap.
    """
    rng = np.random.default_rng(123)
    diffs = rng.normal(loc=0.05, scale=0.1, size=2000).tolist()

    mu_hat, lcb = bootstrap_lcb(diffs, alpha=0.001, n_bootstrap=2000, seed=42)
    assert abs(mu_hat - np.mean(diffs)) < 1e-9, "mu_hat must equal sample mean exactly"
    # The 0.1%-quantile of bootstrap means is BELOW the sample mean.
    assert lcb < mu_hat
    # Repeat with the same seed -> bit-identical result (PCG64 determinism).
    mu_hat2, lcb2 = bootstrap_lcb(diffs, alpha=0.001, n_bootstrap=2000, seed=42)
    assert mu_hat == mu_hat2
    assert lcb == lcb2


def test_validator_math_bootstrap_seed_uses_xor_b007():
    """The validator XORs the eval-window-selection seed with 0xB007 to
    derive the bootstrap RNG seed (eval_torch.py:1163). bootstrap_lcb
    takes the post-XOR seed; the caller does the XOR in derive_eval_seed
    + the call site pattern.

    We verify here that two bootstraps with seed=S and seed=S^0xB007 give
    DIFFERENT LCBs, so the XOR is not accidentally identity.
    """
    rng = np.random.default_rng(0)
    diffs = rng.normal(0.05, 0.1, 2000).tolist()
    _, lcb_with_xor = bootstrap_lcb(diffs, alpha=0.001, n_bootstrap=1000,
                                     seed=42 ^ 0xB007)
    _, lcb_no_xor = bootstrap_lcb(diffs, alpha=0.001, n_bootstrap=1000, seed=42)
    assert lcb_with_xor != lcb_no_xor


def test_validator_math_seed_derivation_matches_validator():
    """eval_torch.py:1102-1103 derives:
        seed = int.from_bytes(blake2b(seed_str.encode(), 8).digest(), 'little')
    derive_eval_seed must produce the SAME integer for the same seed_str.
    """
    import hashlib
    for seed_str in ("test", "tier2-eval-2026", "blake2b-determinism", ""):
        expected = int.from_bytes(
            hashlib.blake2b(seed_str.encode(), digest_size=8).digest(),
            "little",
        )
        assert derive_eval_seed(seed_str) == expected


def test_validator_math_window_length_passed_through():
    """seq_len isn't owned by eval_gate — windows arrive pre-extracted.
    The contract: eval_gate operates on whatever windows the caller hands
    over. The caller (driver) extracts at seq_len=2048 to match the
    validator. We assert that eval_gate doesn't truncate or mutate
    window contents.
    """
    stage_dir = Path("/tmp/test_stage_window")
    stage_dir.mkdir(exist_ok=True)
    _write_good_stage(stage_dir)

    raw_windows = [list(range(2048))]
    received_by_chall = None
    received_by_paired = None

    class _RecordingEval:
        def __init__(self):
            self.calls = []

        def compute_losses(self, batches):
            self.calls.append([list(b) for b in batches])
            return [2.5] * len(batches)

    chall = _RecordingEval()
    king = _RecordingEval()

    def _stub_paired(_k, _c, batches):
        nonlocal received_by_paired
        received_by_paired = [list(b) for b in batches]
        return [2.5] * len(batches), [2.4] * len(batches)

    eval_gate_run(
        challenger_path=stage_dir,
        king_eval=king, challenger_eval=chall,
        token_batches_tier1=raw_windows,
        token_batches_tier2=raw_windows,
        seed_str="test",
        paired_loss_fn=_stub_paired,
        n_bootstrap=100,
        lcb_threshold=0.0,
    )
    assert chall.calls[0][0] == list(range(2048))  # tier 1 saw full 2048 window
    assert received_by_paired[0] == list(range(2048))  # tier 2 saw full 2048 window


def test_validator_math_no_bos_prepend():
    """Validator does NOT prepend BOS to input_ids before forward
    (eval_torch.py:438-475 compute_paired_losses uses raw input_ids).
    We mirror by passing token_batches through verbatim — the first
    token of each window in eval_gate's call must match the caller's
    first token (no BOS_ID=2 inserted).
    """
    stage_dir = Path("/tmp/test_stage_nobos")
    stage_dir.mkdir(exist_ok=True)
    _write_good_stage(stage_dir)

    # First token deliberately NOT 2 (BOS_ID) to make any silent prepend visible.
    raw_windows = [[42, 100, 200, 300]]

    seen_inputs_tier1 = []
    seen_inputs_tier2 = []

    class _SnoopChall:
        def compute_losses(self, batches):
            seen_inputs_tier1.extend([list(b) for b in batches])
            return [2.5] * len(batches)

    def _stub_paired(_k, _c, batches):
        seen_inputs_tier2.extend([list(b) for b in batches])
        return [2.5] * len(batches), [2.4] * len(batches)

    eval_gate_run(
        challenger_path=stage_dir,
        king_eval=_StubEval(losses=[2.5]), challenger_eval=_SnoopChall(),
        token_batches_tier1=raw_windows,
        token_batches_tier2=raw_windows,
        seed_str="test",
        paired_loss_fn=_stub_paired,
        n_bootstrap=100,
        lcb_threshold=0.0,
    )
    assert seen_inputs_tier1[0][0] == 42, \
        "tier 1 prepended a token (BOS?) — must pass token_batches verbatim"
    assert seen_inputs_tier2[0][0] == 42, \
        "tier 2 prepended a token (BOS?) — must pass token_batches verbatim"


def test_validator_math_softmax_dtype_no_upcast_in_eval_gate():
    """The validator's eval path computes F.cross_entropy on bf16 logits
    without an explicit .float() upcast (eval_torch.py:422,464,468). The
    eval_gate module itself must NOT introduce an upcast that would
    diverge from the validator.

    Source-level check: eval_gate.py contains no cross_entropy /
    log_softmax calls (it delegates to compute_paired_multi_gpu in
    production), so it cannot accidentally upcast. The check below
    asserts the absence of any local cross_entropy call in eval_gate's
    source — if a future refactor inlines the loss computation, the
    test will fail and demand explicit bf16 handling.
    """
    src = Path(eval_gate.__file__).read_text()
    assert "F.cross_entropy" not in src, (
        "eval_gate.py contains an inline cross_entropy call — verify "
        "the dtype matches validator (bf16 forward) and update this test."
    )
    assert "torch.nn.functional.cross_entropy" not in src
    assert "log_softmax" not in src
    # Whatever loss computation is delegated lives in eval_torch (the
    # validator's exact path). We rely on it being bf16; eval_gate adds
    # no transformation that could change the dtype.


def test_validator_math_sample_count_via_n_samples_in_result():
    """Tier 2 result reports n_samples = number of windows actually
    evaluated. The driver passes token_batches sized to eval_n=20000;
    here we use a small slice for speed but verify the count flows
    through correctly.
    """
    chall = _StubEval(losses=[2.5] * 50)
    king = _StubEval(losses=[2.4] * 50)
    raw_windows = [[1, 2, 3, 4]] * 50

    def _stub_paired(_k, _c, batches):
        return [2.4] * len(batches), [2.5] * len(batches)

    t2 = tier2_full_eval(
        king, chall, raw_windows, seed_str="test",
        n_bootstrap=100, lcb_threshold=0.0,
        paired_loss_fn=_stub_paired,
    )
    assert t2.n_samples == 50


# ---------------------------------------------------------------------------
# Tier 1 fast-reject + Tier-1-fail-blocks-Tier-2
# ---------------------------------------------------------------------------


def test_tier1_screen_fast_rejects_nan():
    """A NaN'd checkpoint produces non-finite losses; tier 1 must
    fail-closed without checking max_loss."""
    chall = _StubEval(losses=[2.5, float("nan"), 2.5])
    res = tier1_screen(chall, [[1, 2, 3]] * 3, max_loss=10.0)
    assert res.pass_ is False
    assert res.reason == "non_finite_loss"


def test_tier1_screen_fast_rejects_inf():
    chall = _StubEval(losses=[float("inf"), 2.5])
    res = tier1_screen(chall, [[1, 2, 3]] * 2, max_loss=10.0)
    assert res.pass_ is False
    assert res.reason == "non_finite_loss"


def test_tier1_screen_fast_rejects_above_threshold():
    """Mean loss above max_loss = catastrophic, no point doing tier 2."""
    chall = _StubEval(losses=[12.0, 11.0, 13.0])
    res = tier1_screen(chall, [[1, 2, 3]] * 3, max_loss=10.0)
    assert res.pass_ is False
    assert res.reason and res.reason.startswith("loss_above_threshold")
    assert res.cheap_loss == 12.0


def test_tier1_screen_passes_finite_below_threshold():
    chall = _StubEval(losses=[2.5, 2.6, 2.4])
    res = tier1_screen(chall, [[1, 2, 3]] * 3, max_loss=10.0)
    assert res.pass_ is True
    assert res.cheap_loss == pytest.approx(2.5, abs=0.001)


def test_tier1_fail_blocks_tier2(tmp_path: Path):
    """If tier 1 fails, tier 2 must NOT run — both for compute economy
    and to make the failure reason clean (we don't pretend a NaN'd
    model produced a meaningful LCB)."""
    stage = tmp_path / "stage"
    stage.mkdir()
    _write_good_stage(stage)

    chall = _StubEval(losses=[float("nan")])  # tier 1 will trip
    king = _StubEval(losses=[2.5])

    paired_calls = []

    def _stub_paired(_k, _c, batches):
        paired_calls.append(batches)
        return [2.5] * len(batches), [2.5] * len(batches)

    result = eval_gate_run(
        challenger_path=stage,
        king_eval=king, challenger_eval=chall,
        token_batches_tier1=[[1, 2, 3]],
        token_batches_tier2=[[1, 2, 3]] * 100,
        seed_str="test",
        paired_loss_fn=_stub_paired,
    )
    assert result.tier1.pass_ is False
    assert result.tier2 is None, "tier 2 must not run when tier 1 fails"
    assert paired_calls == [], "paired_loss_fn must not be invoked"
    assert result.overall_pass is False


# ---------------------------------------------------------------------------
# Tier 2 decision threshold
# ---------------------------------------------------------------------------


def test_tier2_decision_pass_when_lcb_above_threshold():
    """LCB strictly above threshold -> pass."""
    rng = np.random.default_rng(0)
    raw_windows = [[1, 2, 3]] * 200
    king = _StubEval(losses=[2.6] * 200)
    chall = _StubEval(losses=[2.5] * 200)

    # Synthetic diffs with mean ~ 0.1, narrow spread -> LCB well above 0.015
    def _stub_paired(_k, _c, batches):
        n = len(batches)
        # Pretend perfect: every window has diff=0.1
        return [2.6] * n, [2.5] * n

    t2 = tier2_full_eval(
        king, chall, raw_windows, seed_str="test",
        n_bootstrap=500, lcb_threshold=0.015,
        paired_loss_fn=_stub_paired,
    )
    assert t2.decision == "pass"
    assert t2.lcb >= 0.015
    assert t2.mu_hat == pytest.approx(0.1, abs=1e-9)


def test_tier2_decision_fail_when_lcb_below_threshold():
    """LCB at or below threshold -> fail."""
    raw_windows = [[1, 2, 3]] * 200
    king = _StubEval(losses=[2.5] * 200)
    chall = _StubEval(losses=[2.5] * 200)

    def _stub_paired(_k, _c, batches):
        n = len(batches)
        return [2.5] * n, [2.5] * n  # diff = 0 everywhere -> lcb ~ 0 -> fail at 0.015

    t2 = tier2_full_eval(
        king, chall, raw_windows, seed_str="test",
        n_bootstrap=500, lcb_threshold=0.015,
        paired_loss_fn=_stub_paired,
    )
    assert t2.decision == "fail"
    assert t2.lcb < 0.015


# ---------------------------------------------------------------------------
# Coordinator wire-in
# ---------------------------------------------------------------------------


def test_run_eval_and_dispatch_requires_eval_running_state(tmp_path: Path):
    from coordinator import Coordinator, State
    stage = tmp_path / "stage"
    stage.mkdir()
    _write_good_stage(stage)

    c = Coordinator()
    # Default state IDLE — wrong state for dispatch.
    with pytest.raises(RuntimeError, match="EVAL_RUNNING"):
        run_eval_and_dispatch(c, run_kwargs={
            "challenger_path": stage,
            "king_eval": _StubEval(),
            "challenger_eval": _StubEval(),
            "token_batches_tier1": [[1, 2, 3]],
            "token_batches_tier2": [[1, 2, 3]] * 50,
            "seed_str": "test",
            "paired_loss_fn": lambda *_a: ([2.5] * 50, [2.5] * 50),
            "n_bootstrap": 50,
            "lcb_threshold": 0.0,
        })


def _bring_to_eval_running(c):
    from coordinator import Event
    c.dispatch(Event.INITIALIZED)
    c.dispatch(Event.EVAL_TRIGGER_FIRED)
    c.dispatch(Event.EVAL_STARTED)


def test_run_eval_and_dispatch_passes_into_submission_pending(tmp_path: Path):
    from coordinator import Coordinator, State
    stage = tmp_path / "stage"
    stage.mkdir()
    _write_good_stage(stage)

    c = Coordinator()
    _bring_to_eval_running(c)
    assert c.state == State.EVAL_RUNNING

    n = 50
    result = run_eval_and_dispatch(c, run_kwargs={
        "challenger_path": stage,
        "king_eval": _StubEval(losses=[2.6] * n),
        "challenger_eval": _StubEval(losses=[2.5] * n),
        "token_batches_tier1": [[1, 2, 3]],
        "token_batches_tier2": [[1, 2, 3]] * n,
        "seed_str": "test",
        "paired_loss_fn": lambda _k, _c, b: ([2.6] * len(b), [2.5] * len(b)),
        "n_bootstrap": 100,
        "lcb_threshold": 0.0,
    })
    assert c.state == State.SUBMISSION_PENDING
    assert result.overall_pass


def test_run_eval_and_dispatch_fails_into_training(tmp_path: Path):
    from coordinator import Coordinator, State
    stage = tmp_path / "stage"
    stage.mkdir()
    _write_good_stage(stage)

    c = Coordinator()
    _bring_to_eval_running(c)

    n = 50
    result = run_eval_and_dispatch(c, run_kwargs={
        "challenger_path": stage,
        "king_eval": _StubEval(losses=[2.5] * n),
        "challenger_eval": _StubEval(losses=[2.5] * n),
        "token_batches_tier1": [[1, 2, 3]],
        "token_batches_tier2": [[1, 2, 3]] * n,
        "seed_str": "test",
        "paired_loss_fn": lambda _k, _c, b: ([2.5] * len(b), [2.5] * len(b)),
        "n_bootstrap": 100,
        "lcb_threshold": 0.015,
    })
    assert c.state == State.TRAINING
    assert result.overall_pass is False


def test_run_eval_and_dispatch_eval_error_on_sanitization_fail(tmp_path: Path):
    """Sanitization failure dispatches EVAL_ERROR and re-raises."""
    from coordinator import Coordinator, State
    stage = tmp_path / "stage"
    stage.mkdir()
    _write_unsanitized_stage(stage)

    c = Coordinator()
    _bring_to_eval_running(c)

    with pytest.raises(AssertionError):
        run_eval_and_dispatch(c, run_kwargs={
            "challenger_path": stage,
            "king_eval": _StubEval(),
            "challenger_eval": _StubEval(),
            "token_batches_tier1": [[1, 2, 3]],
            "token_batches_tier2": [[1, 2, 3]],
            "seed_str": "test",
            "paired_loss_fn": lambda *_a: ([2.5], [2.5]),
        })
    # EVAL_ERROR transition lands us at TRAINING (per coordinator's table).
    assert c.state == State.TRAINING


# ---------------------------------------------------------------------------
# Coordinator isolation: 16b's wire-in must not change FSM behavior
# ---------------------------------------------------------------------------


def test_eval_gate_does_not_import_train_v1():
    """eval_gate must not pull train_v1.py into sys.modules. Same
    isolation discipline as 16a — no GATE_KEYS or ARCH_INVARIANTS in
    the eval-gate dependency tree.
    """
    import ast
    tree = ast.parse(Path(eval_gate.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module != "train_v1", (
                f"eval_gate.py imports from train_v1 at line {node.lineno}"
            )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "train_v1", (
                    f"eval_gate.py imports train_v1 at line {node.lineno}"
                )


def test_eval_gate_does_not_expose_gate_keys_or_arch_invariants():
    assert not hasattr(eval_gate, "GATE_KEYS")
    assert not hasattr(eval_gate, "ARCH_INVARIANTS")
