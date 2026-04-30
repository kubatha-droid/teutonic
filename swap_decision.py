"""Swap-decision logic for Teutonic-VIII (Step 16e).

When the king watcher fires NEW_KING_DETECTED, the coordinator transitions
TRAINING -> SWAP_DECISION. This module owns what happens next: do we
re-anchor to the new king (full restart of training trajectory) or
continue our current trajectory and surpass it?

The decision is table-driven over five inputs:

  1. Gap to new king: new_king_nll - our_smoothed_loss (signed nats)
  2. Tokens consumed in current trajectory (sunk cost)
  3. Tokens remaining to total budget (recovery runway)
  4. New king trainability (anti-FT defense; sniper918 pattern)
  5. (Implicit) loss-trajectory slope — captured by our_smoothed_loss

The output is one of three Decision values:

  SWAP    -> dispatch SWAP_APPROVED  -> coordinator transitions to SWAPPING
  CONTINUE-> dispatch SWAP_REJECTED  -> coordinator transitions to TRAINING
  ABORT   -> dispatch FATAL_ERROR    -> coordinator transitions to
                                        TERMINAL_ERROR

Operator override (read fresh at decision time):
  signals/APPROVE_SWAP exists -> force SWAP regardless of computation
  signals/REJECT_SWAP  exists -> force CONTINUE regardless
  Both present                -> REJECT wins (fail-safe to no swap)
  Both absent                  -> use computed decision
  Default-on-timeout (managed by the driver, not this module): SWAP
  per spec (DECISION_TIMEOUT_SEC = 300).

----------------------------------------------------------------------------
Untrainable-king detection (anti-FT defense)
----------------------------------------------------------------------------

Some prior-cycle attackers (sniper918 family) submit fine-tuned models
with deliberately blown-up weights so paired-eval scores well on the
narrow eval distribution but the weights are unusable as a swap target
(any further training diverges immediately). Two cheap state_dict-only
checks catch this without a forward pass:

  - weight_norm_ratio = max(layer L2 norm) / median(layer L2 norm)
    sniper918 baseline: ~145,428x. Reject ratio > 100.
  - max_layernorm_gamma = max(|γ|) over all LN/RMSNorm layers
    sniper918 baseline: ~1943. Reject max γ > 50.

If either threshold is exceeded, the decision is forced to CONTINUE
(no swap). Computed cheaply: state_dict scan, no forward pass, no
eval, no GPU mem.

----------------------------------------------------------------------------
HOTKEY_BURNED design decision (documented per Step 16e relay)
----------------------------------------------------------------------------

(SUBMISSION_PENDING|SUBMISSION_IN_FLIGHT, HOTKEY_BURNED) -> TRAINING in
the 16a FSM table. Reasoning:

  - Hotkey burning and king change are independent events in SN3.
  - Burning a hotkey does not signal a swap — it only signals "rotate
    to next hotkey at next submission".
  - New-king detection (king watcher) is what triggers swap-vs-continue,
    via NEW_KING_DETECTED -> SWAP_DECISION.
  - Routing HOTKEY_BURNED -> SWAP_DECISION would conflate two concerns.
  - The king watcher fires NEW_KING_DETECTED independently when the
    king actually changes; that is the legitimate path into this module.

----------------------------------------------------------------------------
Inert isolation (Step 16-locked)
----------------------------------------------------------------------------

  - Does NOT import train_v1.
  - Does NOT import GATE_KEYS / ARCH_INVARIANTS.
  - Does NOT mutate any global state at import time.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

log = logging.getLogger("swap_decision")

# ---------------------------------------------------------------------------
# Threshold constants — overridable via configs/run_template.yaml swap:
# ---------------------------------------------------------------------------

# If new_king_nll < this, the king is unreachably good for our budget.
# Routes to ABORT -> TERMINAL_ERROR.
ABORT_NLL_FLOOR: float = 2.05

# Minimum gap (our_loss - new_king_nll) to consider swapping.
GAP_LARGE: float = 0.05

# Minimum tokens consumed before a swap is permitted (avoid swap-thrash
# in the first billion tokens).
MIN_SWAP_FLOOR: int = 1_000_000_000

# If tokens_remaining < this, swap penalty (~50min wall-clock + ~0.10
# nats trajectory penalty) is unrecoverable. Stay TRAINING.
SWAP_LATE_CUTOFF: int = 1_000_000_000

# Untrainable-king thresholds (sniper918 reference baseline: ratio
# 145,428x and γ 1943; we reject at much lower bounds).
WEIGHT_NORM_RATIO_MAX: float = 100.0
LAYERNORM_GAMMA_MAX: float = 50.0

# Operator-decision timeout. Driver enforces; this module documents.
DECISION_TIMEOUT_SEC: int = 300


# ---------------------------------------------------------------------------
# Decision type
# ---------------------------------------------------------------------------

class Decision(Enum):
    SWAP = "swap"
    CONTINUE = "continue"
    ABORT = "abort"


@dataclass(frozen=True)
class DecisionInputs:
    new_king_nll: float
    our_smoothed_loss: float
    tokens_consumed: int
    tokens_remaining: int
    king_trainable: bool

    @property
    def gap(self) -> float:
        """Signed gap. Positive => new king is BETTER than us (we trail).
        Lower NLL = better; gap = our_loss - new_king_nll matches the
        run_template.yaml swap.gap_threshold convention."""
        return self.our_smoothed_loss - self.new_king_nll


@dataclass
class DecisionResult:
    decision: Decision
    reason: str
    inputs: DecisionInputs
    operator_override: Optional[str] = None
    computed_decision: Optional[Decision] = None
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Untrainable-king detection
# ---------------------------------------------------------------------------

def _is_layernorm_gamma(name: str) -> bool:
    """Identify LN / RMSNorm gain parameter names. Conservative pattern:
    matches *.weight where the leaf module name contains 'norm' or 'ln'.
    Mirrors the convention used in transformers (RMSNorm.weight,
    LayerNorm.weight, input_layernorm.weight, post_attention_layernorm,
    final_layernorm, etc.).
    """
    if not name.endswith(".weight"):
        return False
    parent = name.rsplit(".", 1)[0].lower()
    leaf = parent.rsplit(".", 1)[-1]
    return ("norm" in leaf) or leaf.endswith("ln") or leaf.startswith("ln")


def _l2_norm(values: Any) -> float:
    """L2 norm over an arbitrary tensor / array / iterable of numbers.
    Avoids a hard torch dependency in this module — accepts torch.Tensor
    via .float().norm() if available, else falls back to math.sqrt(sum
    of squares) over a flat iterable.
    """
    norm_fn = getattr(values, "norm", None)
    if callable(norm_fn):
        try:
            return float(values.float().norm().item())
        except Exception:
            try:
                return float(norm_fn().item())
            except Exception:
                pass
    flat = getattr(values, "flatten", None)
    if callable(flat):
        try:
            seq = list(flat().tolist())
        except Exception:
            seq = None
    else:
        seq = None
    if seq is None:
        try:
            seq = list(values)
        except TypeError:
            seq = [float(values)]
    total = 0.0
    for v in seq:
        if isinstance(v, (list, tuple)):
            total += sum(float(x) * float(x) for x in v)
        else:
            total += float(v) * float(v)
    return math.sqrt(total)


def _abs_max(values: Any) -> float:
    """Maximum absolute value over a tensor / array / iterable."""
    abs_fn = getattr(values, "abs", None)
    max_fn = getattr(values, "max", None)
    if callable(abs_fn) and callable(max_fn):
        try:
            return float(values.abs().max().item())
        except Exception:
            pass
    flat = getattr(values, "flatten", None)
    if callable(flat):
        try:
            seq = list(flat().tolist())
        except Exception:
            seq = None
    else:
        seq = None
    if seq is None:
        try:
            seq = list(values)
        except TypeError:
            seq = [float(values)]
    best = 0.0
    for v in seq:
        if isinstance(v, (list, tuple)):
            for x in v:
                a = abs(float(x))
                if a > best:
                    best = a
        else:
            a = abs(float(v))
            if a > best:
                best = a
    return best


def assert_king_trainable(
    state_dict: Mapping[str, Any],
    *,
    weight_norm_ratio_max: float = WEIGHT_NORM_RATIO_MAX,
    layernorm_gamma_max: float = LAYERNORM_GAMMA_MAX,
) -> bool:
    """Cheap state_dict-only check for the sniper918 untrainable-king
    pattern.

    Returns True if the king passes both thresholds, False otherwise.
    Pure-Python: no forward pass, no GPU memory.

    Args:
        state_dict: any Mapping[str, tensor-like]. Tensors may be torch
            tensors, numpy arrays, or nested-list fallbacks; only .float
            and .norm/.abs/.max are required, with a flat-iterable
            fallback for tests.
        weight_norm_ratio_max: max permitted ratio of max(layer L2) to
            median(layer L2). Defaults to module constant.
        layernorm_gamma_max: max permitted |γ| across all LN/RMSNorm
            layers. Defaults to module constant.
    """
    if not state_dict:
        log.warning("assert_king_trainable: empty state_dict; rejecting")
        return False

    layer_norms: list[float] = []
    max_gamma = 0.0
    for name, tensor in state_dict.items():
        if not name.endswith(".weight"):
            continue
        if _is_layernorm_gamma(name):
            g = _abs_max(tensor)
            if g > max_gamma:
                max_gamma = g
            continue
        n = _l2_norm(tensor)
        if n > 0:
            layer_norms.append(n)

    if not layer_norms:
        log.warning("assert_king_trainable: no non-norm layers; rejecting")
        return False

    layer_norms.sort()
    mid = len(layer_norms) // 2
    if len(layer_norms) % 2 == 1:
        median = layer_norms[mid]
    else:
        median = 0.5 * (layer_norms[mid - 1] + layer_norms[mid])
    if median <= 0:
        log.warning("assert_king_trainable: median layer norm 0; rejecting")
        return False
    ratio = layer_norms[-1] / median

    if ratio > weight_norm_ratio_max:
        log.warning(
            "assert_king_trainable: weight_norm_ratio %.1f > %.1f (sniper918 pattern)",
            ratio, weight_norm_ratio_max,
        )
        return False
    if max_gamma > layernorm_gamma_max:
        log.warning(
            "assert_king_trainable: max_layernorm_gamma %.2f > %.2f (sniper918 pattern)",
            max_gamma, layernorm_gamma_max,
        )
        return False
    return True


# ---------------------------------------------------------------------------
# Operator signal files
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SignalState:
    approve: bool
    reject: bool


def read_operator_signals(signal_dir: Optional[Path]) -> SignalState:
    """Read APPROVE_SWAP / REJECT_SWAP signal files at decision time.

    Both absent  -> SignalState(False, False) -> use computed decision.
    APPROVE only -> force SWAP.
    REJECT  only -> force CONTINUE.
    BOTH present -> REJECT wins (fail-safe to no swap).
    """
    if signal_dir is None:
        return SignalState(False, False)
    p = Path(signal_dir)
    return SignalState(
        approve=(p / "APPROVE_SWAP").exists(),
        reject=(p / "REJECT_SWAP").exists(),
    )


def apply_operator_override(
    computed: Decision, signals: SignalState,
) -> tuple[Decision, Optional[str]]:
    """Apply operator override. Returns (final_decision, override_label
    or None). REJECT wins on both-present per fail-safe convention."""
    if signals.reject:
        if computed == Decision.ABORT:
            # ABORT is irreversible (terminal) — operator REJECT can't
            # rescue an unreachable king. Document the precedence: ABORT
            # wins over operator REJECT to avoid wedging the system in
            # an unwinnable state.
            return Decision.ABORT, None
        return Decision.CONTINUE, "operator_reject"
    if signals.approve:
        if computed == Decision.ABORT:
            # Same precedence: don't override an ABORT. Operator can
            # still abort manually via SHUTDOWN_REQUESTED.
            return Decision.ABORT, None
        return Decision.SWAP, "operator_approve"
    return computed, None


# ---------------------------------------------------------------------------
# Decision table
# ---------------------------------------------------------------------------

def decide(
    inputs: DecisionInputs,
    *,
    abort_nll_floor: float = ABORT_NLL_FLOOR,
    gap_large: float = GAP_LARGE,
    min_swap_floor: int = MIN_SWAP_FLOOR,
    swap_late_cutoff: int = SWAP_LATE_CUTOFF,
) -> tuple[Decision, str]:
    """Pure decision function. Returns (decision, reason).

    Branch order matters — earlier branches short-circuit later ones:

      1. ABORT     if new_king_nll < abort_nll_floor
      2. CONTINUE  if not king_trainable (sniper918 pattern)
      3. CONTINUE  if tokens_remaining < swap_late_cutoff
                   (~50 min wall-clock + ~0.10 nats penalty = unrecoverable)
      4. SWAP      if gap > gap_large AND tokens_consumed > min_swap_floor
      5. CONTINUE  default (small gap, near start)

    Notes:
      - Branch 2 (untrainable) precedes the gap-test so an untrainable
        king with a tempting gap still routes to CONTINUE.
      - Branch 3 (late-run) precedes the SWAP branch because the swap
        penalty is unrecoverable in the final budget tail. Without this
        ordering, a late-run swap with gap > threshold would still
        trigger and burn the remaining budget on an unfinished
        re-anchor.
    """
    # Branch 1: hopelessly-good king -> abort.
    if inputs.new_king_nll < abort_nll_floor:
        return Decision.ABORT, "new_king_below_abort_floor"

    # Branch 2: untrainable king -> stay (sniper918 pattern).
    if not inputs.king_trainable:
        return Decision.CONTINUE, "king_untrainable"

    # Branch 3: too late in the run to absorb swap penalty.
    if inputs.tokens_remaining < swap_late_cutoff:
        return Decision.CONTINUE, "too_late_in_run"

    # Branch 4: meaningful gap, past min-swap floor -> swap.
    gap = inputs.gap
    if gap > gap_large and inputs.tokens_consumed > min_swap_floor:
        return Decision.SWAP, "gap_above_threshold_past_min_floor"

    # Branch 5: default — keep training.
    return Decision.CONTINUE, "below_swap_threshold"


# ---------------------------------------------------------------------------
# Effect handler — wires into the coordinator's SWAP_DECISION state
# ---------------------------------------------------------------------------

def run_swap_decision(
    coordinator,
    *,
    new_king_nll: float,
    our_smoothed_loss: float,
    tokens_consumed: int,
    tokens_remaining: int,
    load_king_state_dict_fn: Callable[[], Mapping[str, Any]],
    signal_dir: Optional[Path] = None,
    abort_nll_floor: float = ABORT_NLL_FLOOR,
    gap_large: float = GAP_LARGE,
    min_swap_floor: int = MIN_SWAP_FLOOR,
    swap_late_cutoff: int = SWAP_LATE_CUTOFF,
    weight_norm_ratio_max: float = WEIGHT_NORM_RATIO_MAX,
    layernorm_gamma_max: float = LAYERNORM_GAMMA_MAX,
) -> DecisionResult:
    """Execute the swap decision from the SWAP_DECISION state.

    Dispatches one of three coordinator events:
      - Decision.SWAP    -> Event.SWAP_APPROVED -> SWAPPING
      - Decision.CONTINUE-> Event.SWAP_REJECTED -> TRAINING
      - Decision.ABORT   -> Event.FATAL_ERROR    -> TERMINAL_ERROR

    The coordinator's existing transition table from 16a routes these
    events; this module makes no FSM-table changes.

    Args:
        coordinator: must be in SWAP_DECISION.
        new_king_nll: king's eval NLL (bf16 — matches validator math).
        our_smoothed_loss: our recent training-loss EMA in nats.
        tokens_consumed: tokens trained so far in the current trajectory.
        tokens_remaining: tokens left in the budget.
        load_king_state_dict_fn: zero-arg callable that returns the new
            king's state_dict for trainability check. Production wraps a
            safetensors loader; tests inject a stub.
        signal_dir: directory holding operator signal files. None means
            "no operator override", which is the right default for
            unattended runs.
    """
    from coordinator import Event, State

    if coordinator.state != State.SWAP_DECISION:
        raise RuntimeError(
            f"run_swap_decision requires SWAP_DECISION; got "
            f"{coordinator.state.value!r}"
        )

    # Trainability is computed before the decision table so the table
    # gets a clean boolean rather than embedded I/O. Failure is treated
    # as "untrainable" — fail-closed.
    try:
        sd = load_king_state_dict_fn()
        king_trainable = assert_king_trainable(
            sd,
            weight_norm_ratio_max=weight_norm_ratio_max,
            layernorm_gamma_max=layernorm_gamma_max,
        )
    except Exception as e:
        log.warning("king state_dict load/check raised %s: %s; treating as untrainable",
                    type(e).__name__, e)
        king_trainable = False

    inputs = DecisionInputs(
        new_king_nll=new_king_nll,
        our_smoothed_loss=our_smoothed_loss,
        tokens_consumed=tokens_consumed,
        tokens_remaining=tokens_remaining,
        king_trainable=king_trainable,
    )

    computed, reason = decide(
        inputs,
        abort_nll_floor=abort_nll_floor,
        gap_large=gap_large,
        min_swap_floor=min_swap_floor,
        swap_late_cutoff=swap_late_cutoff,
    )

    signals = read_operator_signals(signal_dir)
    final, override = apply_operator_override(computed, signals)
    final_reason = reason if override is None else override

    payload = {
        "new_king_nll": new_king_nll,
        "our_smoothed_loss": our_smoothed_loss,
        "tokens_consumed": tokens_consumed,
        "tokens_remaining": tokens_remaining,
        "king_trainable": king_trainable,
        "gap": inputs.gap,
        "computed_decision": computed.value,
        "final_decision": final.value,
        "reason": final_reason,
        "operator_override": override,
    }

    if final == Decision.SWAP:
        coordinator.dispatch(Event.SWAP_APPROVED, **payload)
    elif final == Decision.CONTINUE:
        coordinator.dispatch(Event.SWAP_REJECTED, **payload)
    else:  # ABORT
        coordinator.dispatch(Event.FATAL_ERROR, **payload)

    log.info("swap decision: %s (reason=%s, computed=%s, override=%s)",
             final.value, final_reason, computed.value, override)

    return DecisionResult(
        decision=final,
        reason=final_reason,
        inputs=inputs,
        operator_override=override,
        computed_decision=computed,
        extra=payload,
    )
