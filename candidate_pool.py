"""Multi-candidate stockpile for Teutonic-VIII (Step 16-bridge).

Operator strategy: capture multiple SN3 rotation slots by stockpiling
candidates that each beat the current king, then submitting them in
succession via operator-driven HOTKEY_READY signals.

Lifecycle (full description in commit 16-bridge):

  1. Eval crosses threshold (mu_hat >= CANDIDATE_THRESHOLD,
     lcb >= CANDIDATE_THRESHOLD): create candidate, sanitize, upload to
     R2, evict oldest alive if pool exceeds MAX_ALIVE_CANDIDATES.
  2. NEW_KING_DETECTED fires: mark all alive candidates pending_reval
     (side effect alongside FSM dispatch; does not pause training).
  3. Next full checkpoint: re-eval each pending_reval candidate vs the
     CURRENT king (not historical). Update lcb/mu_hat/king_hash.
     If lcb < REVAL_KILL_THRESHOLD: mark "dead", delete from R2.
  4. HOTKEY_READY signal arrives: pick candidate (explicit id or
     highest-LCB-alive), submit via existing run_submit_flow path.
     On submit: mark candidate "submitted", keep in R2 indefinitely
     for audit. On reject: same — hotkey is burned regardless.

Schema (8 fields per candidate; no original_* — audit history is in logs):
    id, artifact_path, created_at, tokens_consumed_at_eval,
    king_hash, lcb, mu_hat, last_eval_at,
    pending_reval, status

Inert isolation:
  - Does NOT import train_v1.
  - Does NOT expose GATE_KEYS / ARCH_INVARIANTS.
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

log = logging.getLogger("candidate_pool")


# Threshold to qualify for entry into the pool.
CANDIDATE_THRESHOLD: float = 0.015
# Re-eval kill threshold: dead if lcb falls below this against new king.
# Below 0.015 entry threshold by design — a candidate that previously
# qualified at 0.015 vs old king and now sits at 0.012 vs new king is
# still potentially worth holding (not strong enough to enter fresh,
# but the artifact has been uploaded already; not worth the R2 churn
# of deleting + replacing it). We only purge below 0.010.
REVAL_KILL_THRESHOLD: float = 0.010
# Pool capacity. SN3 rolling-5 emission window matches.
MAX_ALIVE_CANDIDATES: int = 5


def _now_iso() -> str:
    """Return current UTC time as ISO8601 with seconds precision."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _candidate_id(tokens_consumed: int, ts: str) -> str:
    """Build a unique candidate id from the eval timestamp + token count.
    Format: cand_{ts}_{tokens_in_billions:.1f}B."""
    billions = tokens_consumed / 1e9
    return f"cand_{ts}_{billions:.1f}B"


@dataclass
class Candidate:
    id: str
    artifact_path: str          # R2 URI ("s3://<bucket>/<prefix>/")
    created_at: str             # ISO8601
    tokens_consumed_at_eval: int
    king_hash: str              # king at last_eval_at
    lcb: float                  # current LCB against king_hash
    mu_hat: float               # current mu_hat against king_hash
    last_eval_at: str           # creation OR most recent re-eval
    pending_reval: bool = False
    status: str = "alive"       # "alive" | "dead" | "submitted"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Candidate":
        return cls(**d)


@dataclass
class CandidatePool:
    """Mutable pool. Persisted via the 16a Persistence interface as a
    list-of-dicts under coordinator-snapshot key 'candidate_pool'.

    R2 lifecycle is delegated via injected callables so the pool stays
    pure-Python testable. Production wires:
      r2_upload_fn   = R2Uploader.sync_dir
      r2_delete_fn   = R2Uploader.delete_prefix
    """
    candidates: list[Candidate] = field(default_factory=list)

    # ---- queries ----------------------------------------------------

    def alive(self) -> list[Candidate]:
        return [c for c in self.candidates if c.status == "alive"]

    def submitted(self) -> list[Candidate]:
        return [c for c in self.candidates if c.status == "submitted"]

    def dead(self) -> list[Candidate]:
        return [c for c in self.candidates if c.status == "dead"]

    def get(self, candidate_id: str) -> Optional[Candidate]:
        for c in self.candidates:
            if c.id == candidate_id:
                return c
        return None

    def best_alive(self) -> Optional[Candidate]:
        """Return the alive candidate with the highest current lcb.
        Ties broken by created_at (older wins — more re-eval signal)."""
        live = self.alive()
        if not live:
            return None
        return max(live, key=lambda c: (c.lcb, -self.candidates.index(c)))

    # ---- mutations: add / evict -------------------------------------

    def add(
        self,
        *,
        artifact_path: str,
        tokens_consumed_at_eval: int,
        king_hash: str,
        lcb: float,
        mu_hat: float,
        r2_delete_fn: Optional[Callable[[str], int]] = None,
        now_fn: Callable[[], str] = _now_iso,
    ) -> tuple[Candidate, Optional[str]]:
        """Create + register a candidate. If pool exceeds MAX_ALIVE,
        LRU-evict the oldest alive (deletes from R2 via r2_delete_fn).

        Returns (new_candidate, evicted_artifact_path or None).

        Caller is responsible for the entry threshold check; this method
        does NOT enforce CANDIDATE_THRESHOLD (so the threshold is
        injected from the eval-gate config, not duplicated here).
        """
        ts = now_fn()
        new = Candidate(
            id=_candidate_id(tokens_consumed_at_eval, ts),
            artifact_path=artifact_path,
            created_at=ts,
            tokens_consumed_at_eval=tokens_consumed_at_eval,
            king_hash=king_hash,
            lcb=lcb,
            mu_hat=mu_hat,
            last_eval_at=ts,
            pending_reval=False,
            status="alive",
        )
        self.candidates.append(new)
        evicted_artifact: Optional[str] = None
        live = self.alive()
        if len(live) > MAX_ALIVE_CANDIDATES:
            # LRU = oldest by created_at. Pool order matches insertion
            # order, so the first alive is the oldest.
            oldest = next(c for c in self.candidates if c.status == "alive")
            evicted_artifact = oldest.artifact_path
            log.info("LRU-evicting candidate %s to keep pool at %d alive",
                     oldest.id, MAX_ALIVE_CANDIDATES)
            # Delete from R2 best-effort.
            if r2_delete_fn is not None:
                try:
                    r2_delete_fn(self._artifact_key(oldest))
                except Exception as e:
                    log.warning("LRU evict R2 delete raised %s; continuing", e)
            # Drop from pool entirely (LRU evictions don't keep history).
            self.candidates = [c for c in self.candidates if c.id != oldest.id]
        return new, evicted_artifact

    @staticmethod
    def _artifact_key(c: Candidate) -> str:
        """Translate a Candidate's artifact_path (s3 URI) to a bucket key
        prefix for R2 delete. Best-effort: strips 's3://<bucket>/' if
        present, else returns as-is."""
        path = c.artifact_path
        if path.startswith("s3://"):
            # s3://bucket/key/prefix/  -> key/prefix/
            without_scheme = path[5:]
            slash = without_scheme.find("/")
            if slash > 0:
                return without_scheme[slash + 1:]
        return path

    # ---- mutations: re-eval lifecycle -------------------------------

    def mark_pending_reval_all_alive(self, current_king_hash: str) -> int:
        """Set pending_reval=True on every alive candidate whose
        king_hash != current_king_hash. Candidates created against the
        current king (race condition: created during pending-reval
        window with new king already current) are not re-flagged.

        Returns the count newly flagged. Idempotent: candidates already
        flagged stay flagged.
        """
        flipped = 0
        for c in self.candidates:
            if c.status != "alive":
                continue
            if c.king_hash == current_king_hash:
                continue
            if not c.pending_reval:
                c.pending_reval = True
                flipped += 1
        if flipped:
            log.info("marked %d candidate(s) pending_reval against king=%s",
                     flipped, current_king_hash[:12])
        return flipped

    def update_after_reval(
        self,
        candidate_id: str,
        *,
        new_king_hash: str,
        new_lcb: float,
        new_mu_hat: float,
        r2_delete_fn: Optional[Callable[[str], int]] = None,
        now_fn: Callable[[], str] = _now_iso,
    ) -> Candidate:
        """Update a candidate after re-eval. Marks dead + deletes from R2
        if new_lcb < REVAL_KILL_THRESHOLD; otherwise stays alive with
        refreshed metrics.

        Raises KeyError if candidate_id is not in the pool. Raises
        RuntimeError if the candidate is not currently alive (re-eval is
        meaningless for dead/submitted candidates).
        """
        c = self.get(candidate_id)
        if c is None:
            raise KeyError(f"unknown candidate id: {candidate_id!r}")
        if c.status != "alive":
            raise RuntimeError(
                f"cannot re-eval candidate {candidate_id!r} with status {c.status!r}"
            )
        c.king_hash = new_king_hash
        c.lcb = new_lcb
        c.mu_hat = new_mu_hat
        c.last_eval_at = now_fn()
        c.pending_reval = False
        if new_lcb < REVAL_KILL_THRESHOLD:
            c.status = "dead"
            log.info("candidate %s killed by re-eval (lcb=%.4f < %.4f)",
                     c.id, new_lcb, REVAL_KILL_THRESHOLD)
            if r2_delete_fn is not None:
                try:
                    r2_delete_fn(self._artifact_key(c))
                except Exception as e:
                    log.warning("dead candidate R2 delete raised %s; continuing", e)
        return c

    # ---- mutations: submission --------------------------------------

    def mark_submitted(self, candidate_id: str) -> Candidate:
        """Flag a candidate as submitted (success or rejected — both
        burn the hotkey). The R2 artifact is preserved for audit."""
        c = self.get(candidate_id)
        if c is None:
            raise KeyError(f"unknown candidate id: {candidate_id!r}")
        c.status = "submitted"
        return c

    # ---- persistence -----------------------------------------------

    def serialize(self) -> list[dict]:
        return [c.to_dict() for c in self.candidates]

    @classmethod
    def deserialize(cls, data: Optional[list[dict]]) -> "CandidatePool":
        if not data:
            return cls()
        return cls(candidates=[Candidate.from_dict(d) for d in data])

    def restore_check_artifacts(
        self,
        artifact_exists_fn: Callable[[str], bool],
    ) -> list[str]:
        """On coordinator restore, validate that R2 still has each
        candidate's artifact. Candidates with missing artifacts are
        marked 'dead' (best-effort cleanup) and the count is logged.

        Returns the list of candidate ids that were dropped.
        artifact_exists_fn takes an artifact key and returns True if
        the artifact is reachable.
        """
        dropped: list[str] = []
        for c in self.candidates:
            if c.status != "alive":
                continue
            try:
                ok = artifact_exists_fn(self._artifact_key(c))
            except Exception as e:
                log.warning("artifact check raised %s for %s; treating as missing",
                            type(e).__name__, c.id)
                ok = False
            if not ok:
                log.warning("candidate %s artifact missing on restore; marking dead",
                            c.id)
                c.status = "dead"
                dropped.append(c.id)
        return dropped
