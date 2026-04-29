"""Source-level contract tests for train_v1.py's training loop.

These don't spin up a real training run — instead they read the source and
check structural invariants that a human reviewer would enforce. The point is
to catch refactors that accidentally move `tokens_consumed += ...` away from
the optimizer.step() boundary, or that decouple --stop-at-tokens from the
final-on-exit checkpoint path.

Contract covered (from the main-run prereq specs):

1. tokens_consumed increments ONLY after optimizer.step(), by exactly
   global_tokens_per_step (world_size × mb × ga × seq_len). No per-microbatch
   or per-grad-accum-substep increments.
2. --stop-at-tokens exits the loop cleanly and falls through to the
   final-on-exit block that writes both full ckpt and submission ckpt.
3. global_tokens_per_step uses all four factors (world_size, mb, ga, seq_len).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

TRAIN_V1 = Path(__file__).resolve().parent.parent / "train_v1.py"


def _src() -> str:
    return TRAIN_V1.read_text()


# --------------------------------------------------------------------------
# Prereq 1: increment placement + step-size definition
# --------------------------------------------------------------------------

def test_tokens_per_step_definition():
    """global_tokens_per_step must be exactly world_size × mb × ga × seq_len."""
    src = _src()
    # Allow the four factors in any order; just verify all four appear in the
    # assignment expression.
    m = re.search(r"global_tokens_per_step\s*=\s*([^\n#]+)", src)
    assert m, "global_tokens_per_step not defined"
    expr = m.group(1)
    for factor in ("args.micro_batch", "args.accum", "args.seq_len", "world_size"):
        assert factor in expr, f"global_tokens_per_step missing {factor}: {expr!r}"


def test_tokens_consumed_increment_follows_optimizer_step():
    """The `tokens_consumed += global_tokens_per_step` line must appear AFTER
    `optimizer.step()` inside the training loop — not inside the grad-accum
    substep loop, not before the step."""
    src = _src()
    lines = src.splitlines()

    # Find optimizer.step() and the token increment in the main loop.
    opt_step_lines = [i for i, l in enumerate(lines)
                      if re.search(r"^\s*optimizer\.step\(\)\s*$", l)]
    incr_lines = [i for i, l in enumerate(lines)
                  if re.search(
                      r"^\s*tokens_consumed\s*\+=\s*global_tokens_per_step\s*$", l)]

    assert len(incr_lines) == 1, (
        f"expected exactly one `tokens_consumed += global_tokens_per_step`, "
        f"got {len(incr_lines)} at lines {incr_lines}"
    )

    # There's also one optimizer.step() in the compile warmup. The TRAINING
    # LOOP one is the one with an `incr_lines[0]` directly after it (within
    # a few lines).
    incr = incr_lines[0]
    train_loop_opt_step = None
    for ls in opt_step_lines:
        # The increment should be within 10 lines after this optimizer.step
        # (allowing a blank-line + comment).
        if 0 < incr - ls <= 10:
            train_loop_opt_step = ls
            break
    assert train_loop_opt_step is not None, (
        f"token increment at line {incr} is not within 10 lines after any "
        f"optimizer.step() (found at {opt_step_lines})"
    )

    # Ensure no increment appears INSIDE the grad-accum inner loop (which
    # would be wrong: per-microbatch counting).
    # Inner loop header:
    inner_loop_lines = [i for i, l in enumerate(lines)
                        if re.search(r"for _ in range\(args\.accum\):", l)]
    for inner in inner_loop_lines:
        # Inner loop runs from inner+1 until the dedent — roughly until
        # optimizer.step(). Check no token increment appears in that range.
        scan_end = next((ls for ls in opt_step_lines if ls > inner), inner + 50)
        for k in range(inner + 1, scan_end):
            assert not re.search(
                r"tokens_consumed\s*\+=", lines[k]
            ), (f"tokens_consumed += inside grad-accum substep loop at line "
                f"{k}: {lines[k]!r}")


def test_no_double_counting():
    """There should be exactly one `tokens_consumed +=` in the whole file."""
    src = _src()
    count = len(re.findall(r"tokens_consumed\s*\+=", src))
    assert count == 1, f"expected 1 `tokens_consumed +=`, got {count}"


# --------------------------------------------------------------------------
# Prereq 3: --stop-at-tokens exits cleanly and triggers final-on-exit writes
# --------------------------------------------------------------------------

def test_stop_at_tokens_check_is_after_increment():
    """The stop-at-tokens check must compare the POST-increment value — else
    we'd under-count and stop one step late on boundary runs."""
    src = _src()
    lines = src.splitlines()

    incr_line = next(i for i, l in enumerate(lines)
                     if re.search(r"tokens_consumed\s*\+=\s*global_tokens_per_step", l))

    stop_check_lines = [i for i, l in enumerate(lines)
                        if re.search(
                            r"args\.stop_at_tokens.*tokens_consumed\s*>=", l)]
    assert len(stop_check_lines) == 1
    assert stop_check_lines[0] > incr_line, (
        "stop-at-tokens check must follow the token increment"
    )


def test_stop_at_tokens_break_leads_to_final_exit_block():
    """The `--stop-at-tokens` check ends with `break`, and the final-on-exit
    block (writing full ckpt + submission) lives AFTER the while loop, so the
    break naturally falls through to it."""
    src = _src()
    lines = src.splitlines()

    # Locate the stop check + break.
    stop_idx = next(i for i, l in enumerate(lines)
                    if re.search(r"args\.stop_at_tokens.*tokens_consumed\s*>=", l))
    # The break statement must be within the next few lines.
    broke = False
    for k in range(stop_idx, min(stop_idx + 6, len(lines))):
        if re.search(r"^\s+break\s*$", lines[k]):
            broke = True
            break
    assert broke, "stop-at-tokens branch does not `break`"

    # Somewhere after the loop body, there must be calls to both
    # `_save_full_ckpt(reason=` and `_save_sub_ckpt(` OR direct saves.
    post = "\n".join(lines[stop_idx:])
    assert "_save_full_ckpt" in post or "save_checkpoint" in post, (
        "no final-on-exit full checkpoint call visible after stop check"
    )
    assert "_save_sub_ckpt" in post or "save_submission_checkpoint" in post, (
        "no final-on-exit submission call visible after stop check"
    )


def test_final_on_exit_writes_independently_for_each_cadence():
    """The final-on-exit path must check full and submission cadences
    independently, so that stopping at a step that coincides with one cadence
    but not the other still produces both artifacts."""
    src = _src()
    # The updated final-on-exit logic uses two booleans.
    assert "need_full" in src and "need_sub" in src, (
        "final-on-exit block should have separate need_full / need_sub checks"
    )


# --------------------------------------------------------------------------
# CLI: --playlist-tokens, --total-tokens, --stop-at-tokens all present
# --------------------------------------------------------------------------

def test_new_cli_flags_present():
    src = _src()
    for flag in ("--playlist-tokens", "--total-tokens", "--stop-at-tokens",
                 "--keep-last-n-submissions"):
        assert flag in src, f"CLI flag {flag} missing"


def test_target_tokens_still_accepted_as_deprecated_alias():
    """Old scripts using --target-tokens must continue to work (warn-on-use)."""
    src = _src()
    # Deprecated alias path in argparse: --playlist-tokens listed alongside
    # --target-tokens in the same add_argument call.
    assert '"--playlist-tokens", "--target-tokens"' in src, (
        "argparse should accept both --playlist-tokens and --target-tokens"
    )
    assert "--target-tokens" in src and "deprecated" in src.lower(), (
        "deprecation warning path missing"
    )
