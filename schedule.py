"""LR-schedule helpers for Teutonic-VIII (follow-up to Step 16e).

Inert WSD (warmup-stable-decay) schedule with a cooldown_mode toggle.
This module is NOT yet imported by train_v1.py — it ships standalone
for unit testing of the cooldown_mode contract. The driver in step
17/18 will route train_v1's existing _wsd_lr() through this module
once integration begins.

----------------------------------------------------------------------------
Phases
----------------------------------------------------------------------------

  Warmup phase   : tokens_consumed < warmup_tokens
                   linear ramp 0 -> peak_lr.
  Stable phase   : warmup_tokens <= tokens_consumed < cooldown_start
                   constant lr = peak_lr.
  Cooldown phase : tokens_consumed >= cooldown_start
                   linear decay peak_lr -> min_lr over cooldown_tokens
                   (clamped at min_lr after total_tokens).

cooldown_start depends on the mode:

  cooldown_mode="auto"   -> cooldown_start = total_tokens - cooldown_tokens
                            (historical default; matches train_v1 _wsd_lr).
  cooldown_mode="manual" -> cooldown_start = +inf until the operator
                            drops signals/REQUEST_COOLDOWN. From that
                            point, cooldown_start = max(tokens_consumed,
                            warmup_tokens). Once latched, the cooldown
                            start point is fixed for the rest of the run.

The latch is intentionally one-way: once cooldown begins, removing the
signal file does NOT cancel cooldown. This avoids LR-jitter from a
flapping signal file.

----------------------------------------------------------------------------
Inert isolation
----------------------------------------------------------------------------

  - Does NOT import train_v1.
  - Does NOT expose GATE_KEYS / ARCH_INVARIANTS.
  - Does NOT mutate global state at import time.
  - No torch dependency — pure Python arithmetic on tokens_consumed.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

log = logging.getLogger("schedule")


REQUEST_COOLDOWN_SIGNAL = "REQUEST_COOLDOWN"


class CooldownMode(Enum):
    AUTO = "auto"
    MANUAL = "manual"


@dataclass
class WSDState:
    """Mutable controller state for a WSD scheduler instance.

    The latch fields (cooldown_started_at_tokens, cooldown_triggered_by)
    persist across calls so the cooldown ramp uses a stable start point
    even if the signal file is removed mid-cooldown.
    """
    cooldown_started_at_tokens: Optional[int] = None
    cooldown_triggered_by: Optional[str] = None  # "auto" | "manual_signal"


@dataclass(frozen=True)
class WSDConfig:
    peak_lr: float
    min_lr: float
    warmup_tokens: int
    cooldown_tokens: int
    total_tokens: int
    cooldown_mode: CooldownMode = CooldownMode.AUTO
    signal_dir: Optional[Path] = None

    def __post_init__(self):
        if self.warmup_tokens < 0 or self.cooldown_tokens < 0 or self.total_tokens < 0:
            raise ValueError("token counts must be >= 0")
        if self.warmup_tokens >= self.total_tokens:
            raise ValueError("warmup_tokens must be < total_tokens")
        if self.peak_lr <= 0:
            raise ValueError("peak_lr must be > 0")
        if self.min_lr < 0 or self.min_lr > self.peak_lr:
            raise ValueError("min_lr must satisfy 0 <= min_lr <= peak_lr")


def _request_cooldown_present(signal_dir: Optional[Path]) -> bool:
    if signal_dir is None:
        return False
    return (Path(signal_dir) / REQUEST_COOLDOWN_SIGNAL).exists()


def _resolve_cooldown_start(
    cfg: WSDConfig, state: WSDState, tokens_consumed: int,
) -> Optional[int]:
    """Return the tokens-consumed value at which cooldown begins, or
    None if cooldown has not started yet.

    Once the latch is set in `state`, it is sticky — the same value is
    returned on every subsequent call regardless of signal-file state.
    """
    if state.cooldown_started_at_tokens is not None:
        return state.cooldown_started_at_tokens

    if cfg.cooldown_mode == CooldownMode.AUTO:
        start = max(cfg.warmup_tokens, cfg.total_tokens - cfg.cooldown_tokens)
        if tokens_consumed >= start:
            state.cooldown_started_at_tokens = start
            state.cooldown_triggered_by = "auto"
            return start
        return None

    # Manual mode: only enter cooldown when the operator's signal lands.
    if _request_cooldown_present(cfg.signal_dir):
        # Anchor the cooldown ramp at the current token count so the
        # ramp is the full cooldown_tokens long regardless of when the
        # operator triggered it. Bound below by warmup_tokens (cooldown
        # must not begin during warmup).
        start = max(tokens_consumed, cfg.warmup_tokens)
        state.cooldown_started_at_tokens = start
        state.cooldown_triggered_by = "manual_signal"
        log.info("manual-mode cooldown latched at tokens_consumed=%d",
                 start)
        return start
    return None


def compute_lr(
    cfg: WSDConfig, state: WSDState, tokens_consumed: int,
) -> float:
    """Return the LR for the given token count.

    Mutates `state` to record the cooldown latch when (and only when)
    cooldown begins. Pure function w.r.t. (cfg, post-call state,
    tokens_consumed).
    """
    if tokens_consumed < 0:
        raise ValueError("tokens_consumed must be >= 0")

    # Warmup phase.
    if tokens_consumed < cfg.warmup_tokens:
        return cfg.peak_lr * tokens_consumed / max(1, cfg.warmup_tokens)

    cooldown_start = _resolve_cooldown_start(cfg, state, tokens_consumed)
    if cooldown_start is None:
        # Stable phase (manual-mode plateau also lands here past
        # total_tokens — operator extension).
        return cfg.peak_lr

    if tokens_consumed < cooldown_start:
        # Still in stable phase; cooldown is latched but not yet active
        # (only possible if a future call sees a smaller tokens_consumed
        # — defensive).
        return cfg.peak_lr

    # Cooldown phase: linear ramp from peak_lr to min_lr over
    # cooldown_tokens, clamped at min_lr.
    progress = (tokens_consumed - cooldown_start) / max(1, cfg.cooldown_tokens)
    progress = min(1.0, max(0.0, progress))
    return cfg.peak_lr + (cfg.min_lr - cfg.peak_lr) * progress


def in_cooldown(state: WSDState) -> bool:
    """Convenience predicate: has the cooldown latch fired yet?"""
    return state.cooldown_started_at_tokens is not None
