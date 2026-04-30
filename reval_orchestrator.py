"""Re-eval orchestrator for the candidate pool (Step 16-bridge).

Runs the OOM-safe re-eval protocol at every full checkpoint:

  1. save_fn()                     -> save current training state to disk
  2. free_training_state_fn()      -> free model + optimizer from GPU
  3. load_king_fn()                -> bring CURRENT king onto GPU
  4. for each pending_reval candidate:
       a. download artifact (via r2_download_fn)
       b. load candidate to GPU
       c. eval_pair_fn(candidate_state_dict, king_state_dict)
       d. update_after_reval (in-place pool mutation)
       e. free candidate from GPU + delete local copy
  5. free king from GPU
  6. restore_training_state_fn()   -> resume training

Critical OOM invariant: training state is fully released (step 2) before
any candidate is loaded (step 4b). On a B200 (192GB), the worst-case
GPU footprint during step 4 is king (~16GB) + one candidate (~16GB) +
forward-pass activations (~1GB per 200-window paired eval) = far under
budget. Sequential candidate processing means we never hold two
candidates simultaneously.

The orchestrator itself is pure-Python with injected callables — no
torch dependency at import time. Tests exercise the full sequence with
mock callables that record the call order, validating the OOM-safety
contract.

Inert isolation:
  - Does NOT import train_v1.
  - Does NOT expose GATE_KEYS / ARCH_INVARIANTS.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

log = logging.getLogger("reval_orchestrator")


@dataclass
class RevalSummary:
    candidates_evaluated: int = 0
    candidates_killed: int = 0
    candidates_kept_alive: int = 0
    skipped_no_pending: bool = False
    sequence: list[str] = field(default_factory=list)


def run_reval_at_checkpoint(
    pool,
    *,
    current_king_hash: str,
    save_fn: Callable[[], None],
    free_training_state_fn: Callable[[], None],
    load_king_fn: Callable[[], Any],
    free_king_fn: Callable[[Any], None],
    download_candidate_fn: Callable[[str, Path], bool],
    load_candidate_fn: Callable[[Path], Any],
    free_candidate_fn: Callable[[Any], None],
    eval_pair_fn: Callable[[Any, Any], tuple[float, float]],
    restore_training_state_fn: Callable[[], None],
    local_workdir: Path,
    r2_delete_fn: Optional[Callable[[str], int]] = None,
) -> RevalSummary:
    """Execute the OOM-safe re-eval protocol. Returns a RevalSummary
    describing what happened.

    Args:
        pool: CandidatePool. Mutated in place via update_after_reval.
        current_king_hash: latest king sha (used to update candidate
            metadata; the king *artifact* is loaded by load_king_fn).
        save_fn: persists training state (model + optimizer + dataloader
            cursor) to disk. Production wraps checkpoint.save_checkpoint.
        free_training_state_fn: releases the training model + optimizer
            from GPU. Production: del model; del optimizer; gc.collect();
            torch.cuda.empty_cache().
        load_king_fn: brings the current king's weights onto GPU and
            returns whatever handle eval_pair_fn expects.
        free_king_fn: takes the handle from load_king_fn and frees it.
        download_candidate_fn: (artifact_key, local_path) -> bool.
            Production wraps R2Uploader.download_file.
        load_candidate_fn: (local_path) -> handle. Loads the candidate
            artifact onto GPU.
        free_candidate_fn: takes the candidate handle and frees it.
        eval_pair_fn: (candidate_handle, king_handle) -> (lcb, mu_hat).
            Runs the 200-window paired eval; returns the bridge's
            decision metrics.
        restore_training_state_fn: re-loads training state from disk.
            Production wraps checkpoint.load_latest_checkpoint.
        local_workdir: scratch dir for downloaded candidate artifacts.
            Per-candidate subdirs are deleted after each eval.
        r2_delete_fn: forwarded to pool.update_after_reval; if a
            candidate is killed (lcb < REVAL_KILL_THRESHOLD), delete
            its R2 prefix. None = best-effort no-op.
    """
    summary = RevalSummary()

    pending = [c for c in pool.alive() if c.pending_reval]
    if not pending:
        summary.skipped_no_pending = True
        log.info("re-eval at checkpoint: no pending candidates; skipping")
        return summary

    log.info("re-eval at checkpoint: %d candidate(s) pending", len(pending))

    # Step 1: save current training state.
    summary.sequence.append("save_training")
    save_fn()

    # Step 2: free training state from GPU. CRITICAL — must precede any
    # candidate or king load to keep the OOM budget intact.
    summary.sequence.append("free_training")
    free_training_state_fn()

    # Step 3: load current king onto GPU.
    summary.sequence.append("load_king")
    king_handle = load_king_fn()

    try:
        # Step 4: per-candidate sequential evaluation.
        for c in pending:
            cand_workdir = Path(local_workdir) / c.id
            try:
                summary.sequence.append(f"download:{c.id}")
                ok = download_candidate_fn(pool._artifact_key(c), cand_workdir)
                if not ok:
                    log.warning("candidate %s download failed; skipping re-eval",
                                c.id)
                    continue

                summary.sequence.append(f"load_candidate:{c.id}")
                cand_handle = load_candidate_fn(cand_workdir)

                try:
                    summary.sequence.append(f"eval_pair:{c.id}")
                    new_lcb, new_mu_hat = eval_pair_fn(cand_handle, king_handle)
                finally:
                    summary.sequence.append(f"free_candidate:{c.id}")
                    free_candidate_fn(cand_handle)

                # Update in pool (handles dead/alive split + R2 delete).
                pool.update_after_reval(
                    c.id,
                    new_king_hash=current_king_hash,
                    new_lcb=new_lcb,
                    new_mu_hat=new_mu_hat,
                    r2_delete_fn=r2_delete_fn,
                )
                summary.candidates_evaluated += 1
                refreshed = pool.get(c.id)
                if refreshed.status == "dead":
                    summary.candidates_killed += 1
                else:
                    summary.candidates_kept_alive += 1

            finally:
                # Best-effort delete of the local scratch dir per
                # candidate so disk doesn't fill over a long run.
                _rm_tree_best_effort(cand_workdir)
    finally:
        # Step 5: free king from GPU regardless of per-candidate errors.
        summary.sequence.append("free_king")
        try:
            free_king_fn(king_handle)
        except Exception as e:
            log.warning("free_king_fn raised %s; continuing to restore",
                        type(e).__name__)

    # Step 6: restore training state.
    summary.sequence.append("restore_training")
    restore_training_state_fn()

    log.info(
        "re-eval at checkpoint complete: evaluated=%d killed=%d kept_alive=%d",
        summary.candidates_evaluated,
        summary.candidates_killed,
        summary.candidates_kept_alive,
    )
    return summary


def _rm_tree_best_effort(p: Path) -> None:
    if not p.exists():
        return
    try:
        import shutil
        shutil.rmtree(p)
    except Exception as e:
        log.warning("scratch dir cleanup failed %s: %s", p, e)
