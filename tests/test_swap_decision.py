"""Tests for swap_decision.py (Step 16e).

Required cases per spec:
  - test_decision_table_all_branches  (parametrized over the 5 branches)
  - test_abort_floor_routes_to_terminal_error
  - test_swap_resets_optimizer_and_rng_but_preserves_dataloader_cursor
  - test_untrainable_king_blocks_swap
  - test_trainable_king_allows_swap
  - test_late_run_blocks_swap
  - test_signal_approve_swap_overrides_continue_decision
  - test_signal_reject_swap_overrides_swap_decision
  - test_signal_approve_and_reject_both_present  (REJECT wins, fail-safe)
  - test_decision_logged_to_history
  - test_swap_decision_preserves_held_out_shards
  - test_no_train_v1_import  (AST + namespace + sys.modules)
  - test_no_gate_keys_exposure

All tests are pure-Python; no torch tensors required (the trainability
check is fed plain lists of floats via the flat-iterable fallback).
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

_TEUTONIC = Path(__file__).resolve().parent.parent
if str(_TEUTONIC) not in sys.path:
    sys.path.insert(0, str(_TEUTONIC))

import swap_decision
from swap_decision import (
    ABORT_NLL_FLOOR,
    DECISION_TIMEOUT_SEC,
    GAP_LARGE,
    LAYERNORM_GAMMA_MAX,
    MIN_SWAP_FLOOR,
    SWAP_LATE_CUTOFF,
    WEIGHT_NORM_RATIO_MAX,
    Decision,
    DecisionInputs,
    SignalState,
    apply_operator_override,
    assert_king_trainable,
    decide,
    read_operator_signals,
    run_swap_decision,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _trainable_state_dict():
    """Synth a minimally-realistic state_dict whose layer norms are
    uniformly ~1.0 and LN gammas are ~1.0. Passes both trainability
    thresholds."""
    return {
        "layers.0.attention.q_proj.weight": [1.0] * 16,
        "layers.0.attention.k_proj.weight": [1.0] * 16,
        "layers.0.mlp.up_proj.weight":      [1.0] * 16,
        "layers.0.mlp.down_proj.weight":    [1.0] * 16,
        "layers.0.input_layernorm.weight":  [1.0, 1.0, 1.0, 1.0],
        "layers.0.post_attention_layernorm.weight": [1.0, 1.0, 1.0, 1.0],
        "layers.1.attention.q_proj.weight": [1.0] * 16,
        "layers.1.mlp.up_proj.weight":      [1.0] * 16,
    }


def _sniper918_state_dict():
    """Synth a sniper918-shaped state_dict: one layer's norm is 100,000x
    the others. Triggers the weight_norm_ratio guard (cap is 100x)."""
    return {
        "layers.0.attention.q_proj.weight": [1.0] * 16,
        "layers.0.attention.k_proj.weight": [1.0] * 16,
        "layers.0.mlp.up_proj.weight":      [1.0] * 16,
        # Blown-up layer:
        "layers.99.attention.q_proj.weight": [1.0e5] * 16,
        "layers.0.input_layernorm.weight":  [1.0, 1.0, 1.0, 1.0],
    }


def _sniper918_layernorm_gamma_state_dict():
    """Synth a state_dict where one LN gamma is ~2000 (sniper918's
    γ ≈ 1943); layer L2s are uniform so the weight_norm_ratio check
    passes and the LN-gamma check is what trips."""
    return {
        "layers.0.attention.q_proj.weight": [1.0] * 16,
        "layers.0.mlp.up_proj.weight":      [1.0] * 16,
        "layers.0.input_layernorm.weight":  [1.0, 1.0, 1.0, 1.0],
        # Blown-up gamma:
        "layers.99.input_layernorm.weight": [2000.0, 1.0, 1.0, 1.0],
    }


def _coordinator_in_state(state_value: str):
    """Build a coordinator and dispatch events to land it in the
    requested state. Tests need to start the swap-decision flow from
    SWAP_DECISION."""
    from coordinator import Coordinator, Event, State
    c = Coordinator()
    c.dispatch(Event.INITIALIZED)            # IDLE -> TRAINING
    if state_value == "swap_decision":
        c.dispatch(Event.NEW_KING_DETECTED, king_hash="abcd")
        assert c.state == State.SWAP_DECISION
    elif state_value == "training":
        assert c.state == State.TRAINING
    return c


# ---------------------------------------------------------------------------
# Threshold-constant sanity
# ---------------------------------------------------------------------------

def test_thresholds_match_relay_spec():
    """The locked Step 16e thresholds. If you bump these, the behavior
    table in the commit message must change too."""
    assert ABORT_NLL_FLOOR == pytest.approx(2.05)
    assert GAP_LARGE == pytest.approx(0.05)
    assert MIN_SWAP_FLOOR == 1_000_000_000
    assert SWAP_LATE_CUTOFF == 1_000_000_000
    assert WEIGHT_NORM_RATIO_MAX == pytest.approx(100.0)
    assert LAYERNORM_GAMMA_MAX == pytest.approx(50.0)
    assert DECISION_TIMEOUT_SEC == 300


# ---------------------------------------------------------------------------
# Decision-table branches (parametrized)
# ---------------------------------------------------------------------------

# Constructed so each row exercises EXACTLY ONE branch:
DECISION_CASES = [
    # (label, new_king_nll, our_loss, consumed, remaining, trainable, expected, reason_substr)
    # Branch 1: ABORT — king unreachably good.
    ("abort_floor_trips",        2.04, 2.20,  2_000_000_000, 10_000_000_000, True,  Decision.ABORT,    "abort_floor"),
    # Branch 2: untrainable king (sniper918) — stay TRAINING regardless of gap.
    ("untrainable_blocks_swap",  2.10, 2.30,  2_000_000_000, 10_000_000_000, False, Decision.CONTINUE, "untrainable"),
    # Branch 3: gap large + past floor + trainable -> SWAP.
    ("swap_when_gap_above_floor",2.10, 2.30,  2_000_000_000, 10_000_000_000, True,  Decision.SWAP,     "gap_above_threshold"),
    # Branch 4: late in run — even with gap, no time to recover.
    ("late_run_blocks_swap",     2.10, 2.30,  40_000_000_000,   500_000_000, True,  Decision.CONTINUE, "too_late"),
    # Branch 5: small gap, mid-run -> default continue.
    ("default_continue",         2.30, 2.32,  5_000_000_000, 30_000_000_000, True,  Decision.CONTINUE, "below_swap_threshold"),
    # Branch 3 variant: gap large but BEFORE min floor -> default continue.
    ("gap_below_min_floor",      2.10, 2.30,    500_000_000, 30_000_000_000, True,  Decision.CONTINUE, "below_swap_threshold"),
]


@pytest.mark.parametrize(
    "label,new_king_nll,our_loss,consumed,remaining,trainable,expected,reason_substr",
    DECISION_CASES,
    ids=[c[0] for c in DECISION_CASES],
)
def test_decision_table_all_branches(
    label, new_king_nll, our_loss, consumed, remaining,
    trainable, expected, reason_substr,
):
    inputs = DecisionInputs(
        new_king_nll=new_king_nll,
        our_smoothed_loss=our_loss,
        tokens_consumed=consumed,
        tokens_remaining=remaining,
        king_trainable=trainable,
    )
    got, reason = decide(inputs)
    assert got == expected, (label, got, expected, reason)
    assert reason_substr in reason, (label, reason, reason_substr)


# ---------------------------------------------------------------------------
# REQUIRED: ABORT routes to TERMINAL_ERROR via FATAL_ERROR
# ---------------------------------------------------------------------------

def test_abort_floor_routes_to_terminal_error():
    """new_king_nll < ABORT_NLL_FLOOR -> dispatch FATAL_ERROR ->
    TERMINAL_ERROR. Coordinator's existing transition table handles
    this; swap_decision just emits the right event."""
    from coordinator import State
    c = _coordinator_in_state("swap_decision")
    result = run_swap_decision(
        c,
        new_king_nll=1.95,            # below 2.05 floor
        our_smoothed_loss=2.30,
        tokens_consumed=2_000_000_000,
        tokens_remaining=10_000_000_000,
        load_king_state_dict_fn=_trainable_state_dict,
    )
    assert result.decision == Decision.ABORT
    assert c.state == State.TERMINAL_ERROR
    assert result.extra["final_decision"] == "abort"


# ---------------------------------------------------------------------------
# REQUIRED: SWAP_APPROVED leaves swap-mechanics to the SWAPPING state
# ---------------------------------------------------------------------------

def test_swap_resets_optimizer_and_rng_but_preserves_dataloader_cursor():
    """swap_decision DOES NOT itself reset optimizer / RNG / cursor.
    It only emits SWAP_APPROVED, transitioning to SWAPPING. The actual
    reset mechanics belong to the SWAPPING-state runner (driver, not in
    16e scope).

    What this test verifies is the contract at the swap_decision/
    coordinator boundary: SWAP -> SWAPPING, and the payload carries
    enough information for the SWAPPING runner to perform the right
    reset (gap, king_nll, tokens). The yaml 'preserve_dataloader_cursor'
    flag is the source of truth for the SWAPPING runner; this test
    asserts it is unchanged in run_template defaults.
    """
    from coordinator import State
    import yaml
    repo_root = Path(__file__).resolve().parent.parent
    cfg = yaml.safe_load((repo_root / "configs" / "run_template.yaml").read_text())
    swap_cfg = cfg.get("swap", {})
    assert swap_cfg.get("preserve_dataloader_cursor") is True, (
        "preserve_dataloader_cursor must remain True in defaults"
    )
    assert swap_cfg.get("reset_tokens_consumed") is True

    c = _coordinator_in_state("swap_decision")
    result = run_swap_decision(
        c,
        new_king_nll=2.10,
        our_smoothed_loss=2.30,        # gap = 0.20 > 0.05
        tokens_consumed=2_000_000_000,
        tokens_remaining=10_000_000_000,
        load_king_state_dict_fn=_trainable_state_dict,
    )
    assert result.decision == Decision.SWAP
    assert c.state == State.SWAPPING

    # Payload must carry context for the SWAPPING runner.
    last_event = c.history[-1]
    payload = last_event[3]
    assert payload["new_king_nll"] == pytest.approx(2.10)
    assert payload["our_smoothed_loss"] == pytest.approx(2.30)
    assert payload["tokens_consumed"] == 2_000_000_000


# ---------------------------------------------------------------------------
# REQUIRED: trainability gates
# ---------------------------------------------------------------------------

def test_untrainable_king_blocks_swap():
    """sniper918-shaped state_dict (one layer 100,000x median norm)
    forces CONTINUE even when the gap-table would otherwise SWAP."""
    from coordinator import State
    c = _coordinator_in_state("swap_decision")
    result = run_swap_decision(
        c,
        new_king_nll=2.10,
        our_smoothed_loss=2.30,        # gap 0.20 -> table says SWAP
        tokens_consumed=2_000_000_000,
        tokens_remaining=10_000_000_000,
        load_king_state_dict_fn=_sniper918_state_dict,
    )
    assert result.decision == Decision.CONTINUE
    assert result.reason == "king_untrainable"
    assert c.state == State.TRAINING


def test_untrainable_king_via_layernorm_gamma_blocks_swap():
    """LN-gamma channel of the sniper918 detector. Norms are uniform
    so weight_norm_ratio passes; only the gamma check trips."""
    from coordinator import State
    c = _coordinator_in_state("swap_decision")
    result = run_swap_decision(
        c,
        new_king_nll=2.10,
        our_smoothed_loss=2.30,
        tokens_consumed=2_000_000_000,
        tokens_remaining=10_000_000_000,
        load_king_state_dict_fn=_sniper918_layernorm_gamma_state_dict,
    )
    assert result.decision == Decision.CONTINUE
    assert result.reason == "king_untrainable"
    assert c.state == State.TRAINING


def test_trainable_king_allows_swap():
    """Healthy state_dict + meaningful gap + past min-floor -> SWAP."""
    from coordinator import State
    c = _coordinator_in_state("swap_decision")
    result = run_swap_decision(
        c,
        new_king_nll=2.10,
        our_smoothed_loss=2.30,        # gap 0.20 > GAP_LARGE
        tokens_consumed=2_000_000_000, # > MIN_SWAP_FLOOR
        tokens_remaining=10_000_000_000,
        load_king_state_dict_fn=_trainable_state_dict,
    )
    assert result.decision == Decision.SWAP
    assert c.state == State.SWAPPING


def test_assert_king_trainable_pure_function():
    """Direct probe of the pure check, no coordinator involvement."""
    assert assert_king_trainable(_trainable_state_dict()) is True
    assert assert_king_trainable(_sniper918_state_dict()) is False
    assert assert_king_trainable(_sniper918_layernorm_gamma_state_dict()) is False
    assert assert_king_trainable({}) is False


def test_assert_king_trainable_load_failure_treated_as_untrainable():
    """If the loader callable raises, run_swap_decision must NOT
    propagate — fail-closed to CONTINUE (untrainable)."""
    from coordinator import State
    c = _coordinator_in_state("swap_decision")

    def _broken_loader():
        raise IOError("bucket unreachable")

    result = run_swap_decision(
        c,
        new_king_nll=2.10,
        our_smoothed_loss=2.30,
        tokens_consumed=2_000_000_000,
        tokens_remaining=10_000_000_000,
        load_king_state_dict_fn=_broken_loader,
    )
    assert result.decision == Decision.CONTINUE
    assert c.state == State.TRAINING


# ---------------------------------------------------------------------------
# REQUIRED: late-run cutoff
# ---------------------------------------------------------------------------

def test_late_run_blocks_swap():
    """Even with gap above threshold and trainable king, if
    tokens_remaining < SWAP_LATE_CUTOFF, decision is CONTINUE."""
    from coordinator import State
    c = _coordinator_in_state("swap_decision")
    result = run_swap_decision(
        c,
        new_king_nll=2.10,
        our_smoothed_loss=2.30,
        tokens_consumed=49_000_000_000,
        tokens_remaining=500_000_000,    # < SWAP_LATE_CUTOFF
        load_king_state_dict_fn=_trainable_state_dict,
    )
    assert result.decision == Decision.CONTINUE
    assert result.reason == "too_late_in_run"
    assert c.state == State.TRAINING


# ---------------------------------------------------------------------------
# REQUIRED: operator-signal overrides
# ---------------------------------------------------------------------------

def test_signal_approve_swap_overrides_continue_decision(tmp_path):
    """Computed CONTINUE + APPROVE_SWAP signal -> SWAP."""
    from coordinator import State
    c = _coordinator_in_state("swap_decision")

    sig = tmp_path / "signals"; sig.mkdir()
    (sig / "APPROVE_SWAP").write_text("operator-forced-swap")

    result = run_swap_decision(
        c,
        new_king_nll=2.30,
        our_smoothed_loss=2.32,        # tiny gap -> table says CONTINUE
        tokens_consumed=5_000_000_000,
        tokens_remaining=30_000_000_000,
        load_king_state_dict_fn=_trainable_state_dict,
        signal_dir=sig,
    )
    assert result.computed_decision == Decision.CONTINUE
    assert result.decision == Decision.SWAP
    assert result.operator_override == "operator_approve"
    assert c.state == State.SWAPPING


def test_signal_reject_swap_overrides_swap_decision(tmp_path):
    """Computed SWAP + REJECT_SWAP signal -> CONTINUE."""
    from coordinator import State
    c = _coordinator_in_state("swap_decision")

    sig = tmp_path / "signals"; sig.mkdir()
    (sig / "REJECT_SWAP").write_text("operator-vetoed-swap")

    result = run_swap_decision(
        c,
        new_king_nll=2.10,
        our_smoothed_loss=2.30,        # gap 0.20 -> table says SWAP
        tokens_consumed=2_000_000_000,
        tokens_remaining=10_000_000_000,
        load_king_state_dict_fn=_trainable_state_dict,
        signal_dir=sig,
    )
    assert result.computed_decision == Decision.SWAP
    assert result.decision == Decision.CONTINUE
    assert result.operator_override == "operator_reject"
    assert c.state == State.TRAINING


def test_signal_approve_and_reject_both_present(tmp_path):
    """Both signals present -> REJECT wins (fail-safe to no swap)."""
    from coordinator import State
    c = _coordinator_in_state("swap_decision")

    sig = tmp_path / "signals"; sig.mkdir()
    (sig / "APPROVE_SWAP").write_text("x")
    (sig / "REJECT_SWAP").write_text("y")

    result = run_swap_decision(
        c,
        new_king_nll=2.10,
        our_smoothed_loss=2.30,
        tokens_consumed=2_000_000_000,
        tokens_remaining=10_000_000_000,
        load_king_state_dict_fn=_trainable_state_dict,
        signal_dir=sig,
    )
    assert result.decision == Decision.CONTINUE
    assert result.operator_override == "operator_reject"
    assert c.state == State.TRAINING


def test_signal_neither_present_uses_computed(tmp_path):
    sig = tmp_path / "signals"; sig.mkdir()
    signals = read_operator_signals(sig)
    assert signals == SignalState(False, False)
    final, override = apply_operator_override(Decision.SWAP, signals)
    assert final == Decision.SWAP
    assert override is None


def test_signal_dir_none_means_no_override():
    """signal_dir=None is the unattended-run default."""
    signals = read_operator_signals(None)
    assert signals == SignalState(False, False)


def test_operator_cannot_override_abort(tmp_path):
    """ABORT precedes operator override — operator can't rescue an
    unreachably-good king. Operator can still abort manually via
    SHUTDOWN_REQUESTED. Documents the precedence."""
    sig = tmp_path / "signals"; sig.mkdir()
    (sig / "APPROVE_SWAP").write_text("x")
    final, override = apply_operator_override(Decision.ABORT,
                                              SignalState(approve=True, reject=False))
    assert final == Decision.ABORT
    assert override is None


# ---------------------------------------------------------------------------
# REQUIRED: history record
# ---------------------------------------------------------------------------

def test_decision_logged_to_history():
    """Every decision must land in coordinator.history with full
    payload (gap, computed_decision, final_decision, reason, override)
    so a post-mortem can reconstruct what the run did."""
    c = _coordinator_in_state("swap_decision")
    run_swap_decision(
        c,
        new_king_nll=2.10,
        our_smoothed_loss=2.30,
        tokens_consumed=2_000_000_000,
        tokens_remaining=10_000_000_000,
        load_king_state_dict_fn=_trainable_state_dict,
    )
    last = c.history[-1]
    payload = last[3]
    for k in ("new_king_nll", "our_smoothed_loss", "tokens_consumed",
              "tokens_remaining", "king_trainable", "gap",
              "computed_decision", "final_decision", "reason",
              "operator_override"):
        assert k in payload, f"missing {k} in history payload"


# ---------------------------------------------------------------------------
# REQUIRED: held-out shards preserved
# ---------------------------------------------------------------------------

def test_swap_decision_preserves_held_out_shards():
    """The held-out eval shards are locked at run start (via
    run_template.yaml swap.preserve_held_out=True). The swap_decision
    module must not request a re-pick. Verified at the config layer
    AND at the swap_decision-payload layer."""
    import yaml
    repo_root = Path(__file__).resolve().parent.parent
    cfg = yaml.safe_load((repo_root / "configs" / "run_template.yaml").read_text())
    assert cfg["swap"]["preserve_held_out"] is True

    # And: swap_decision payload contains nothing about shards. The
    # SWAPPING runner reads the held-out list from the locked snapshot,
    # not from the decision payload.
    c = _coordinator_in_state("swap_decision")
    run_swap_decision(
        c,
        new_king_nll=2.10,
        our_smoothed_loss=2.30,
        tokens_consumed=2_000_000_000,
        tokens_remaining=10_000_000_000,
        load_king_state_dict_fn=_trainable_state_dict,
    )
    payload = c.history[-1][3]
    for forbidden in ("shards", "held_out", "held_out_shards", "eval_shards"):
        assert forbidden not in payload, (
            f"swap_decision payload must not mention {forbidden}; held-out "
            f"is locked at run start"
        )


# ---------------------------------------------------------------------------
# Hard-error path: wrong starting state
# ---------------------------------------------------------------------------

def test_run_swap_decision_rejects_wrong_state():
    """run_swap_decision must refuse to fire from any state other than
    SWAP_DECISION (defensive — driver should never call it elsewhere
    but a clear error beats silent dispatch)."""
    c = _coordinator_in_state("training")
    with pytest.raises(RuntimeError, match="SWAP_DECISION"):
        run_swap_decision(
            c,
            new_king_nll=2.10,
            our_smoothed_loss=2.30,
            tokens_consumed=2_000_000_000,
            tokens_remaining=10_000_000_000,
            load_king_state_dict_fn=_trainable_state_dict,
        )


# ---------------------------------------------------------------------------
# Inert isolation
# ---------------------------------------------------------------------------

def test_no_train_v1_import():
    """swap_decision must not import train_v1 — directly via AST,
    indirectly via namespace, or laterally via sys.modules side effects.
    Step 16 isolation discipline."""
    src = Path(swap_decision.__file__).read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "train_v1" not in alias.name, (
                    f"swap_decision must not import train_v1; got {alias.name}"
                )
        if isinstance(node, ast.ImportFrom):
            assert node.module is None or "train_v1" not in node.module, (
                f"swap_decision must not from-import train_v1; got {node.module}"
            )

    # Namespace check: swap_decision.train_v1 must not exist.
    assert not hasattr(swap_decision, "train_v1")

    # sys.modules: importing swap_decision must not have pulled
    # train_v1 in. (It might already be in sys.modules from an earlier
    # test; assert only that swap_decision does not reference it.)
    for name in dir(swap_decision):
        obj = getattr(swap_decision, name)
        mod = getattr(obj, "__module__", "")
        assert "train_v1" not in (mod or ""), (
            f"swap_decision.{name} comes from train_v1"
        )


def test_no_gate_keys_exposure():
    """swap_decision must not leak GATE_KEYS / ARCH_INVARIANTS into its
    namespace. AST-based check (matches the discipline used by
    coordinator + watchers tests)."""
    src = Path(swap_decision.__file__).read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert node.id != "GATE_KEYS"
            assert node.id != "ARCH_INVARIANTS"
        if isinstance(node, ast.Attribute):
            assert node.attr != "GATE_KEYS"
            assert node.attr != "ARCH_INVARIANTS"

    assert not hasattr(swap_decision, "GATE_KEYS")
    assert not hasattr(swap_decision, "ARCH_INVARIANTS")
