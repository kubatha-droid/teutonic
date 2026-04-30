"""MORNING_REVIEW.md generator (Step 16-bridge).

Operator-facing decision file. Updated whenever there are alive
candidates or pending decisions. Format mirrors the bridge relay's
sample exactly: status header, alive-candidate cards with submit
instructions, recent-events log.

The driver (step 17/18) calls render_morning_review periodically
(e.g., on each candidate-pool mutation + after each watcher event)
and writes the output to MORNING_REVIEW.md atomically.

Inert isolation:
  - Does NOT import train_v1.
  - Does NOT expose GATE_KEYS / ARCH_INVARIANTS.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional


@dataclass
class RunStatus:
    name: str                       # e.g., "run-001"
    generated_at: str               # ISO8601 short
    tokens_consumed: int
    total_tokens: int
    current_king_repo: str          # e.g., "xyz/abc-12"
    current_king_nll: float
    current_king_accepted_at: str   # "HH:MM UTC"
    next_checkpoint_estimate: str = ""  # e.g., "12.5B tokens, est. 5 min"


@dataclass
class EventEntry:
    ts: str                         # "YYYY-MM-DD HH:MM UTC"
    description: str


def _format_progress(consumed: int, total: int) -> str:
    if total <= 0:
        return f"{consumed/1e9:.1f}B / 0B (0%)"
    pct = 100.0 * consumed / total
    return f"{consumed/1e9:.1f}B / {total/1e9:.0f}B ({pct:.1f}%)"


def _candidate_block(c, status: RunStatus, signal_dir: str) -> list[str]:
    lines = [f"### Candidate {c.id}"]
    if c.pending_reval:
        lines.append(f"- Status: alive (PENDING RE-EVAL)")
        lines.append(
            f"- Last evaluated against king {c.king_hash} "
            f"(now deposed): LCB={c.lcb:.4f}, mu_hat={c.mu_hat:.4f}"
        )
        lines.append(
            f"- King changed to {status.current_king_repo} at "
            f"{status.current_king_accepted_at}"
        )
        lines.append(
            f"- Will re-evaluate at next checkpoint"
            + (f" (~{status.next_checkpoint_estimate})"
               if status.next_checkpoint_estimate else "")
        )
        lines.append("- Action: wait for re-eval before deciding")
    else:
        lines.append("- Status: alive")
        lines.append(
            f"- Evaluated against current king {c.king_hash}: "
            f"LCB={c.lcb:.4f}, mu_hat={c.mu_hat:.4f}"
        )
        lines.append(f"- Last eval: {c.last_eval_at}")
        lines.append(f"- R2 location: {c.artifact_path}")
        lines.append("- To submit (default — picks highest-LCB alive):")
        lines.append(f"    echo \"<wallet>:<hotkey-name>\" > {signal_dir}/HOTKEY_READY")
        lines.append("- To submit explicitly:")
        lines.append(
            f"    echo \"<wallet>:<hotkey-name>:{c.id}\" > {signal_dir}/HOTKEY_READY"
        )
    return lines


def render_morning_review(
    status: RunStatus,
    candidates: Iterable,
    *,
    events: Optional[Iterable[EventEntry]] = None,
    signal_dir: str = "signals",
) -> str:
    """Render MORNING_REVIEW.md as a string.

    candidates: iterable of Candidate objects. Only alive + pending_reval
        candidates appear in the active-candidates section. Submitted
        and dead candidates are summarized in counts only.
    events: optional list of EventEntry. Most-recent-last; the renderer
        does not sort, the caller controls ordering.
    """
    cands = list(candidates)
    alive = [c for c in cands if c.status == "alive"]
    submitted = [c for c in cands if c.status == "submitted"]
    dead = [c for c in cands if c.status == "dead"]

    lines: list[str] = []
    lines.append(f"# Teutonic-VIII {status.name} — Status")
    lines.append(f"Generated: {status.generated_at}")
    lines.append(
        f"Run progress: {_format_progress(status.tokens_consumed, status.total_tokens)}"
    )
    lines.append(
        f"Current king: {status.current_king_repo} "
        f"(NLL {status.current_king_nll:.2f}, accepted {status.current_king_accepted_at})"
    )
    lines.append("")
    lines.append(f"## Active candidates ({len(alive)} alive)")
    if not alive:
        lines.append("")
        lines.append(
            "No alive candidates. Training continues; next qualifying eval "
            "will create a candidate."
        )
    else:
        for c in alive:
            lines.append("")
            lines.extend(_candidate_block(c, status, signal_dir))
    lines.append("")
    lines.append(
        f"## Summary ({len(submitted)} submitted, {len(dead)} dead this run)"
    )
    if submitted:
        for c in submitted:
            lines.append(
                f"- submitted: {c.id} (LCB={c.lcb:.4f}, mu_hat={c.mu_hat:.4f})"
            )
    if dead:
        for c in dead:
            lines.append(
                f"- dead: {c.id} (final LCB={c.lcb:.4f} vs {c.king_hash})"
            )
    lines.append("")
    lines.append("## Recent events")
    if events:
        for ev in events:
            lines.append(f"- {ev.ts}: {ev.description}")
    else:
        lines.append("(no events yet)")
    lines.append("")
    return "\n".join(lines)
