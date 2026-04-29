"""
Shard loader for Teutonic Subnet 3 training pipeline.

Design property: no document boundary tokens are expected in training data.
This matches the validator's evaluation distribution (raw packed shards,
no separators). DO NOT "fix" this by inserting <eos>, <bos>, or
<end_of_turn> anywhere in the data pipeline — it would create a train/eval
distribution mismatch that breaks LCB at submission time.

Verified empirically: 0 special tokens in 16.5M inspected tokens across
11 shards.

Deterministic properties for resume correctness:
- Playlist: seed=42 + committed exclude list -> same shard_order on any
  machine
- seq_perm: hashlib.sha256((shard_id, visit_number)) -> same perm on any
  machine, any process
- Per-rank offsetting: rank r consumes seq_perm[r::world_size]
  deterministically

Do not use Python's built-in hash() anywhere in this module — it is
salted per-process since Python 3.3 and would break resume.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import requests
import torch

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Module-level constants
# --------------------------------------------------------------------------

FORBIDDEN_TRAINING_TOKEN_IDS: frozenset[int] = frozenset({0, 1, 2, 4, 5, 106})
# 0=<pad>, 1=<eos>, 2=<bos>, 4=<mask>, 5=<multimodal>, 106=<end_of_turn>
# ID 3 (<unk>) is NOT forbidden — legitimate from rare Unicode.

SHARD_URL_TEMPLATE = (
    "https://s3.hippius.com/teutonic-sn3/dataset/v2/shards/shard_{:06d}.npy"
)
MANIFEST_URL = "https://s3.hippius.com/teutonic-sn3/dataset/v2/manifest.json"

_SEED_BYTES = 4  # first N bytes of sha256 -> uint32 seed for numpy Generator


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def get_seq_perm(shard_id: int, visit_number: int, n_seqs: int) -> np.ndarray:
    """Deterministic permutation of [0, n_seqs) seeded by
    (shard_id, visit_number). Uses hashlib.sha256 for cross-process
    stability (Python's hash() is salted per-process since 3.3)."""
    seed_bytes = f"{shard_id}:{visit_number}".encode()
    seed = int.from_bytes(hashlib.sha256(seed_bytes).digest()[:_SEED_BYTES], "big")
    rng = np.random.default_rng(seed)
    return rng.permutation(n_seqs)


def _shard_id_from_key(key: str) -> int:
    """'dataset/v2/shards/shard_000047.npy' -> 47"""
    stem = Path(key).stem  # 'shard_000047'
    return int(stem.split("_")[1])


def derive_rank_positions(global_seq_idx: int, rank: int,
                          world_size: int, count: int) -> list[int]:
    """Given a global sequence cursor and (rank, world_size), return the
    `count` absolute positions this rank would consume next.

    Formula: rank r's k-th position = global_seq_idx + rank + k*world_size.
    Stride is world_size, so ranks interleave disjointly across a shard's
    seq_perm. Primitive for dataloader-position reinterpretation at
    world-size-change resume: the checkpoint records a single global_seq_idx
    per active shard; each new rank derives its own positions at load time.
    """
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    if rank < 0 or rank >= world_size:
        raise ValueError(f"rank {rank} out of range [0, {world_size})")
    if count < 0:
        raise ValueError(f"count must be >= 0, got {count}")
    return [global_seq_idx + rank + i * world_size for i in range(count)]


def _atomic_write_text(path: Path, content: str) -> None:
    """Write text via tmp + os.replace (atomic on same filesystem)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content)
    os.replace(tmp, path)


def _sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _retry_delay(attempt: int, base: float = 5.0, cap: float = 60.0) -> float:
    """Exponential backoff capped at `cap` seconds. attempt is 1-indexed."""
    return min(base * (2 ** (attempt - 1)), cap)


def _is_transient_http_error(exc: BaseException) -> bool:
    """Retry on network timeouts, connection errors, and 5xx server errors.
    Do NOT retry on 4xx (permanent) or other errors (programming bugs)."""
    if isinstance(exc, (requests.Timeout, requests.ConnectionError)):
        return True
    if isinstance(exc, requests.HTTPError):
        resp = getattr(exc, "response", None)
        return resp is not None and resp.status_code >= 500
    return False


def fetch_manifest(url: str = MANIFEST_URL, max_attempts: int = 5,
                   request_timeout: float = 30.0) -> dict:
    """Fetch the v2 manifest JSON from S3 with retries on transient errors.

    Hippius S3 has been observed to return intermittent timeouts (~1/3 of
    requests) while staying functionally up. Retry on Timeout / Connection
    / 5xx; surface any 4xx immediately."""
    last_exc: Optional[BaseException] = None
    for attempt in range(1, max_attempts + 1):
        try:
            r = requests.get(url, timeout=request_timeout)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last_exc = e
            if not _is_transient_http_error(e) or attempt == max_attempts:
                raise
            delay = _retry_delay(attempt)
            log.warning(
                "manifest fetch attempt %d/%d failed (%r); retrying in %.0fs",
                attempt, max_attempts, e, delay,
            )
            time.sleep(delay)
    raise RuntimeError("unreachable") from last_exc  # pragma: no cover


# --------------------------------------------------------------------------
# ShardPlaylist — immutable training playlist
# --------------------------------------------------------------------------

class ShardPlaylist:
    """Immutable training shard playlist.

    shard_order layout: [training_ids..., spare_ids...]
      - positions [0, n_training_shards): training range
      - positions [n_training_shards, n_training_shards + n_spare_shards): spares
    """

    def __init__(
        self,
        shard_order: list[int],
        n_training_shards: int,
        n_spare_shards: int,
        shard_token_counts: dict[int, int],
        seed: int,
        target_tokens: int,
        actual_tokens: int,
        excluded_ids: list[int],
        generated_at: str,
    ):
        assert len(shard_order) == n_training_shards + n_spare_shards, (
            f"shard_order has {len(shard_order)} entries, "
            f"expected {n_training_shards} + {n_spare_shards}"
        )
        self.shard_order = list(shard_order)
        self.n_training_shards = n_training_shards
        self.n_spare_shards = n_spare_shards
        self.shard_token_counts = dict(shard_token_counts)
        self.seed = seed
        self.target_tokens = target_tokens
        self.actual_tokens = actual_tokens
        self.excluded_ids = list(excluded_ids)
        self.generated_at = generated_at

    # ---- construction ----------------------------------------------------

    @staticmethod
    def generate(
        manifest: dict,
        exclude_shard_ids: set[int],
        target_tokens: int = 150_000_000_000,
        n_spare_shards: int = 9,
        seed: int = 42,
        output_path: Optional[str] = None,
    ) -> "ShardPlaylist":
        # 1. Collect eligible (shard_id, n_tokens) from manifest, then
        #    sort by shard_id for canonical ordering.
        #    Manifest's native order is NOT stable across ingest runs
        #    (observed: IDs interleave when upstream resumes from a
        #    checkpoint). Sorting makes the playlist a pure function of
        #    (seed, eligible_ID_set), independent of manifest insertion order.
        #    Do NOT iterate range(N) — manifest IDs are sparse.
        entries: list[tuple[int, int]] = []
        for s in manifest["shards"]:
            sid = _shard_id_from_key(s["key"])
            if sid in exclude_shard_ids:
                continue
            entries.append((sid, int(s["n_tokens"])))
        if not entries:
            raise ValueError("No eligible shards after exclusion")
        entries.sort(key=lambda e: e[0])

        # 2. Deterministic permutation.
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(entries))
        permuted = [entries[i] for i in perm]

        # 3. Walk until cumulative tokens >= target.
        cumulative = 0
        n_training: Optional[int] = None
        for i, (_sid, ntok) in enumerate(permuted):
            cumulative += ntok
            if cumulative >= target_tokens:
                n_training = i + 1
                break
        if n_training is None:
            raise ValueError(
                f"Total eligible tokens ({cumulative}) < target ({target_tokens})"
            )

        # 4. Need n_training + n_spare entries.
        if len(permuted) < n_training + n_spare_shards:
            raise ValueError(
                f"Not enough eligible shards: have {len(permuted)}, "
                f"need {n_training + n_spare_shards}"
            )

        sel = permuted[: n_training + n_spare_shards]
        shard_order = [sid for sid, _ in sel]
        shard_token_counts = {sid: ntok for sid, ntok in sel}
        actual_tokens = sum(ntok for _, ntok in permuted[:n_training])

        playlist = ShardPlaylist(
            shard_order=shard_order,
            n_training_shards=n_training,
            n_spare_shards=n_spare_shards,
            shard_token_counts=shard_token_counts,
            seed=seed,
            target_tokens=target_tokens,
            actual_tokens=actual_tokens,
            excluded_ids=sorted(exclude_shard_ids),
            generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        )
        if output_path:
            playlist.save(output_path)
        return playlist

    # ---- persistence -----------------------------------------------------

    def save(self, path: str) -> None:
        data = {
            "seed": self.seed,
            "target_tokens": self.target_tokens,
            "actual_tokens": self.actual_tokens,
            "n_training_shards": self.n_training_shards,
            "n_spare_shards": self.n_spare_shards,
            "excluded_ids": self.excluded_ids,
            "shard_order": self.shard_order,
            "shard_token_counts": {
                str(k): v for k, v in self.shard_token_counts.items()
            },
            "generated_at": self.generated_at,
        }
        _atomic_write_text(Path(path), json.dumps(data, indent=2))

    @staticmethod
    def load(path: str) -> "ShardPlaylist":
        data = json.loads(Path(path).read_text())
        return ShardPlaylist(
            shard_order=data["shard_order"],
            n_training_shards=data["n_training_shards"],
            n_spare_shards=data["n_spare_shards"],
            shard_token_counts={
                int(k): int(v) for k, v in data["shard_token_counts"].items()
            },
            seed=data["seed"],
            target_tokens=data["target_tokens"],
            actual_tokens=data["actual_tokens"],
            excluded_ids=data["excluded_ids"],
            generated_at=data["generated_at"],
        )

    # ---- lookup ----------------------------------------------------------

    def shard_at(self, playlist_idx: int) -> int:
        if playlist_idx < 0 or playlist_idx >= self.n_training_shards:
            raise IndexError(
                f"playlist_idx {playlist_idx} out of training range "
                f"[0, {self.n_training_shards})"
            )
        return self.shard_order[playlist_idx]

    def spare_at(self, spare_idx: int) -> int:
        if spare_idx < 0 or spare_idx >= self.n_spare_shards:
            raise IndexError(
                f"spare_idx {spare_idx} out of range [0, {self.n_spare_shards})"
            )
        return self.shard_order[self.n_training_shards + spare_idx]

    def token_count(self, shard_id: int) -> int:
        return self.shard_token_counts[shard_id]


# --------------------------------------------------------------------------
# ActiveShard — an in-memory mmap'd shard in the interleaving pool
# --------------------------------------------------------------------------

@dataclass
class ActiveShard:
    shard_id: int
    playlist_idx: int
    visit_number: int          # always 0 for 150B run (no playlist wrap)
    n_seqs: int
    seq_perm: np.ndarray
    position_in_perm: int      # count of seqs THIS rank has already drawn
    mmap: np.memmap = field(repr=False)

    def next_raw_seq_idx(self, rank: int, world_size: int) -> Optional[int]:
        """Return the absolute sequence index this rank should consume next,
        by looking up seq_perm[position_in_perm * world_size + rank].
        Returns None if the shard is exhausted for this rank."""
        raw = self.position_in_perm * world_size + rank
        if raw >= self.n_seqs:
            return None
        return int(self.seq_perm[raw])

    def exhausted(self, rank: int, world_size: int) -> bool:
        return self.position_in_perm * world_size + rank >= self.n_seqs


# --------------------------------------------------------------------------
# InterleavedShardLoader
# --------------------------------------------------------------------------

class InterleavedShardLoader:
    """Multi-shard interleaving loader with rank-aware sequence offsetting.

    - Pool of n_concurrent_shards active mmaps; round-robin across them.
    - Per-rank offsetting: rank r consumes seq_perm[r::world_size] of each
      shard. No cross-rank coordination required.
    - Background prefetch thread (daemon) downloads upcoming shards and
      evicts stale cached files.
    - Spare-shard fallback on download/checksum failure, logged.
    - State is deterministic and (get_state, restore_state) roundtrips.
    """

    def __init__(
        self,
        playlist: ShardPlaylist,
        cache_dir: str,
        manifest: dict,
        seq_len: int = 2048,
        n_concurrent_shards: int = 4,
        prefetch_ahead: int = 3,
        cache_retain: int = 2,
        rank: int = 0,
        world_size: int = 1,
        start_prefetch: bool = True,
    ):
        self.playlist = playlist
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.seq_len = seq_len
        self.n_concurrent_shards = n_concurrent_shards
        self.prefetch_ahead = prefetch_ahead
        self.cache_retain = cache_retain
        self.rank = rank
        self.world_size = world_size

        self.manifest_by_id: dict[int, dict] = {
            _shard_id_from_key(s["key"]): s for s in manifest["shards"]
        }

        self.active_shards: list[ActiveShard] = []
        self.next_playlist_idx: int = 0
        self.next_spare_idx: int = 0
        self.total_sequences_yielded: int = 0
        self.rr_cursor: int = 0

        self.substitution_log = self.cache_dir.parent / "spare_substitutions.log"

        self._download_lock = threading.Lock()
        self._stop_prefetch = threading.Event()
        self._prefetch_thread: Optional[threading.Thread] = None

        # Initial pool fill (synchronous — happens on __init__).
        initial = min(self.n_concurrent_shards, self.playlist.n_training_shards)
        for _ in range(initial):
            if not self._load_next_shard_into_pool():
                break

        if start_prefetch:
            self._start_prefetch_thread()

    # ---- download + checksum --------------------------------------------

    def _shard_path(self, shard_id: int) -> Path:
        return self.cache_dir / f"shard_{shard_id:06d}.npy"

    def _tmp_download_path(self, shard_id: int) -> Path:
        """Per-rank scratch path for in-flight downloads.

        Two DDP ranks on the same box share cache_dir and may race on the
        same shard. The previous single shared tmp path caused inode aliasing:
        rank A would rename its tmp -> final while rank B still held a file
        descriptor against the renamed inode, so rank B's remaining writes
        landed inside `final` and corrupted it (caught later by sha256
        verification, but wasted the download). Including the rank in the
        suffix makes each rank's tmp a disjoint file."""
        return self.cache_dir / f"shard_{shard_id:06d}.npy.downloading.r{self.rank}"

    def _download_shard(self, shard_id: int, max_attempts: int = 5) -> None:
        """Stream, checksum-verify, atomic rename. Idempotent if cached.

        Retries on transient network errors (Timeout/Connection/5xx).
        Checksum mismatch is NOT retried (indicates corrupt upstream or
        stale manifest — retrying would loop forever).

        Two levels of serialization:
        - `self._download_lock` is a threading.Lock — serializes downloads
          of the same shard across threads within this rank (prefetch
          thread + training thread).
        - `fcntl.flock` on a per-shard lock file — serializes downloads
          across DDP ranks sharing the same cache_dir. Without it, 8 ranks
          all see `final.exists() == False` simultaneously and each pulls
          its own copy from Hippius (8× bandwidth, 128 concurrent HTTPS
          connections). With it, one rank downloads, others wait on the
          lock then find the completed file in cache.
        """
        final = self._shard_path(shard_id)
        if final.exists():
            return
        with self._download_lock:
            if final.exists():
                return
            if shard_id not in self.manifest_by_id:
                raise RuntimeError(f"shard {shard_id} not present in manifest")

            # Inter-process lock: one downloader at a time per shard_id
            # across all ranks on this host. Other ranks block here; when
            # they acquire the lock they re-check `final.exists()` and
            # skip the download if the leader already populated the cache.
            lock_path = final.with_suffix(".npy.dl_lock")
            with open(lock_path, "w") as lock_f:
                t_lock = time.time()
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
                lock_wait_s = time.time() - t_lock
                if lock_wait_s > 1.0:
                    log.info(
                        "shard %d: waited %.1fs for flock (another rank was "
                        "downloading)", shard_id, lock_wait_s,
                    )
                # Re-check after acquiring the inter-process lock.
                if final.exists():
                    log.info(
                        "shard %d: cache populated by peer rank during flock "
                        "wait; skipping download", shard_id,
                    )
                    return

                self._download_shard_inner(shard_id, final, max_attempts)

    def _download_shard_inner(self, shard_id: int, final: Path,
                              max_attempts: int) -> None:
        """Actual download, called under both threading and inter-process
        locks. Extracted so the locking boilerplate stays small."""
        expected_sha = self.manifest_by_id[shard_id]["sha256"]
        url = SHARD_URL_TEMPLATE.format(shard_id)
        tmp = self._tmp_download_path(shard_id)

        last_exc: Optional[BaseException] = None
        for attempt in range(1, max_attempts + 1):
            if tmp.exists():
                tmp.unlink()
            t0 = time.time()
            try:
                log.info("downloading shard %d (attempt %d/%d)",
                         shard_id, attempt, max_attempts)
                with requests.get(url, stream=True, timeout=120) as r:
                    r.raise_for_status()
                    with open(tmp, "wb") as f:
                        for chunk in r.iter_content(chunk_size=8 * 1024 * 1024):
                            if chunk:
                                f.write(chunk)
                actual_sha = _sha256_file(tmp)
                if actual_sha != expected_sha:
                    tmp.unlink()
                    raise RuntimeError(
                        f"checksum mismatch for shard {shard_id}: "
                        f"expected {expected_sha[:16]}..., "
                        f"got {actual_sha[:16]}..."
                    )
                os.replace(tmp, final)
                dt = time.time() - t0
                size_gb = final.stat().st_size / 1e9
                log.info("downloaded shard %d (%.2f GB in %.1fs)",
                         shard_id, size_gb, dt)
                return
            except Exception as e:
                last_exc = e
                if tmp.exists():
                    tmp.unlink()
                if not _is_transient_http_error(e) or attempt == max_attempts:
                    raise
                delay = _retry_delay(attempt)
                log.warning(
                    "shard %d attempt %d/%d failed (%r); retrying in %.0fs",
                    shard_id, attempt, max_attempts, e, delay,
                )
                time.sleep(delay)
        raise RuntimeError("unreachable") from last_exc  # pragma: no cover

    # ---- active-shard materialization -----------------------------------

    def _materialize(
        self, shard_id: int, playlist_idx: int, visit_number: int = 0
    ) -> ActiveShard:
        self._download_shard(shard_id)
        path = self._shard_path(shard_id)
        mmap = np.load(str(path), mmap_mode="r")
        n_seqs = len(mmap) // self.seq_len
        seq_perm = get_seq_perm(shard_id, visit_number, n_seqs)
        return ActiveShard(
            shard_id=shard_id,
            playlist_idx=playlist_idx,
            visit_number=visit_number,
            n_seqs=n_seqs,
            seq_perm=seq_perm,
            position_in_perm=0,
            mmap=mmap,
        )

    def _log_spare_substitution(
        self, playlist_idx: int, intended_id: int, exc: BaseException,
        spare_idx: int, spare_id: int,
    ) -> None:
        entry = {
            "timestamp": time.time(),
            "playlist_idx": playlist_idx,
            "intended_shard_id": intended_id,
            "failure_reason": f"{type(exc).__name__}: {exc}",
            "substituted_spare_idx": spare_idx,
            "substituted_shard_id": spare_id,
        }
        self.substitution_log.parent.mkdir(parents=True, exist_ok=True)
        with open(self.substitution_log, "a") as f:
            f.write(json.dumps(entry) + "\n")
        log.warning("spare substitution: %s", entry)

    def _load_shard_with_fallback(self, playlist_idx: int) -> ActiveShard:
        intended = self.playlist.shard_at(playlist_idx)
        try:
            return self._materialize(intended, playlist_idx)
        except (RuntimeError, requests.RequestException, OSError) as e:
            last_exc: BaseException = e
            while self.next_spare_idx < self.playlist.n_spare_shards:
                spare = self.playlist.spare_at(self.next_spare_idx)
                self._log_spare_substitution(
                    playlist_idx, intended, last_exc, self.next_spare_idx, spare,
                )
                self.next_spare_idx += 1
                try:
                    return self._materialize(spare, playlist_idx)
                except (RuntimeError, requests.RequestException, OSError) as e2:
                    last_exc = e2
                    continue
            raise RuntimeError(
                f"all spares exhausted; playlist_idx={playlist_idx} unloadable"
            ) from last_exc

    def _load_next_shard_into_pool(self) -> bool:
        if self.next_playlist_idx >= self.playlist.n_training_shards:
            return False
        shard = self._load_shard_with_fallback(self.next_playlist_idx)
        self.active_shards.append(shard)
        self.next_playlist_idx += 1
        return True

    def _retire_at(self, idx: int) -> None:
        shard = self.active_shards.pop(idx)
        # mmap releases when ActiveShard goes out of scope; explicit delete
        # for clarity on Linux (inode persists while other fds hold it).
        del shard.mmap

    # ---- main draw path --------------------------------------------------

    def next_batch(self, batch_size: int) -> torch.Tensor:
        """Return an (batch_size, seq_len) int64 CPU tensor.

        Round-robin across active shards. Per-rank offsetting: rank r
        draws positions r, r+world_size, r+2*world_size, ... from each
        shard's seq_perm.
        """
        out = np.empty((batch_size, self.seq_len), dtype=np.int64)
        for b in range(batch_size):
            out[b] = self._draw_one_sequence()
            self.total_sequences_yielded += 1
        return torch.from_numpy(out)

    def _draw_one_sequence(self) -> np.ndarray:
        max_attempts = (
            self.playlist.n_training_shards + self.playlist.n_spare_shards + 2
        )
        attempts = 0
        while True:
            attempts += 1
            if attempts > max_attempts:
                raise RuntimeError(
                    f"_draw_one_sequence: exceeded {max_attempts} attempts"
                )
            if not self.active_shards:
                if not self._load_next_shard_into_pool():
                    raise RuntimeError(
                        "playlist exhausted and no active shards remain"
                    )
                continue
            idx = self.rr_cursor % len(self.active_shards)
            shard = self.active_shards[idx]
            if shard.exhausted(self.rank, self.world_size):
                self._retire_at(idx)
                # Keep rr_cursor at idx: what was at idx+1 is now at idx.
                self._load_next_shard_into_pool()  # may return False; OK.
                continue
            seq_idx = shard.next_raw_seq_idx(self.rank, self.world_size)
            assert seq_idx is not None
            start = seq_idx * self.seq_len
            seq = np.asarray(shard.mmap[start : start + self.seq_len]).astype(np.int64)
            shard.position_in_perm += 1
            self.rr_cursor = idx + 1  # next call's round-robin starting point
            return seq

    # ---- checkpoint state ------------------------------------------------

    def get_state(self) -> dict:
        """Primary per-shard cursor is `global_seq_idx` (= position_in_perm *
        world_size_at_save). Per-rank positions are derived at load time from
        global_seq_idx + current world_size, so no per-rank state is saved —
        that's what makes world-size-change resume well-defined.
        """
        return {
            "next_playlist_idx": self.next_playlist_idx,
            "next_spare_idx": self.next_spare_idx,
            "total_sequences_yielded": self.total_sequences_yielded,
            "rr_cursor": self.rr_cursor,
            "world_size_at_save": self.world_size,
            "active_shards": [
                {
                    "shard_id": s.shard_id,
                    "playlist_idx": s.playlist_idx,
                    "visit_number": s.visit_number,
                    "global_seq_idx": s.position_in_perm * self.world_size,
                }
                for s in self.active_shards
            ],
        }

    def restore_state(self, state: dict) -> None:
        """Replace current active pool with the one described by state.
        seq_perm is regenerated deterministically (not stored).

        Accepts two on-disk formats:
          - new: active_shards entries carry `global_seq_idx` (+ top-level
            `world_size_at_save`). Per-rank position_in_perm is derived at
            load time as `global_seq_idx // current_world_size`.
          - legacy: active_shards entries carry `position_in_perm` directly.
            Reinterpreted via `global_seq_idx = position_in_perm * saved_ws`
            (saved_ws inferred from state if present, else self.world_size).

        On world-size change, rounding divides up to `current_world_size - 1`
        sequences per active shard at the boundary (re-read or skipped).
        Primer accepts this as noise on 50B-scale runs.
        """
        self.next_playlist_idx = int(state["next_playlist_idx"])
        self.next_spare_idx = int(state["next_spare_idx"])
        self.total_sequences_yielded = int(state["total_sequences_yielded"])
        self.rr_cursor = int(state.get("rr_cursor", 0))
        saved_world_size = int(state.get("world_size_at_save", self.world_size))
        # Close current mmaps.
        for s in self.active_shards:
            del s.mmap
        self.active_shards.clear()
        # Rebuild from state.
        for entry in state["active_shards"]:
            shard = self._materialize(
                int(entry["shard_id"]),
                int(entry["playlist_idx"]),
                int(entry.get("visit_number", 0)),
            )
            # Primary path: global_seq_idx present (new format).
            if "global_seq_idx" in entry:
                global_seq_idx = int(entry["global_seq_idx"])
            else:
                # Legacy fallback: recompute from position_in_perm.
                global_seq_idx = int(entry["position_in_perm"]) * saved_world_size
            # Derive this rank's position_in_perm at current world_size.
            shard.position_in_perm = global_seq_idx // self.world_size
            self.active_shards.append(shard)

    # ---- prefetch worker -------------------------------------------------

    def _start_prefetch_thread(self) -> None:
        self._prefetch_thread = threading.Thread(
            target=self._prefetch_worker, daemon=True, name="shard-prefetch",
        )
        self._prefetch_thread.start()

    def _prefetch_worker(self) -> None:
        while not self._stop_prefetch.is_set():
            try:
                self._prefetch_upcoming()
                self._evict_old_shards()
            except Exception as e:  # never let the worker die silently
                log.warning("prefetch worker error: %r", e)
            if self._stop_prefetch.wait(60):
                return

    def _prefetch_upcoming(self) -> None:
        for i in range(self.prefetch_ahead):
            pl_idx = self.next_playlist_idx + i
            if pl_idx >= self.playlist.n_training_shards:
                return
            shard_id = self.playlist.shard_at(pl_idx)
            if self._shard_path(shard_id).exists():
                continue
            try:
                self._download_shard(shard_id)
            except Exception as e:
                log.warning(
                    "prefetch: shard %d download failed: %r (will fall "
                    "back to spare at draw time if still failing)",
                    shard_id, e,
                )

    def _evict_old_shards(self) -> None:
        """Delete cached .npy files not in the protected set, keeping at
        most `cache_retain` unprotected files (LRU by mtime)."""
        protected: set[int] = set()
        for s in self.active_shards:
            protected.add(s.shard_id)
        for i in range(self.prefetch_ahead):
            pl_idx = self.next_playlist_idx + i
            if pl_idx < self.playlist.n_training_shards:
                protected.add(self.playlist.shard_at(pl_idx))

        unprotected: list[tuple[int, Path]] = []
        for p in self.cache_dir.glob("shard_*.npy"):
            try:
                sid = int(p.stem.split("_")[1])
            except (IndexError, ValueError):
                continue
            if sid not in protected:
                unprotected.append((sid, p))

        if len(unprotected) <= self.cache_retain:
            return
        # Sort by mtime ascending (oldest first). Drop all but the newest
        # cache_retain.
        unprotected.sort(key=lambda x: x[1].stat().st_mtime)
        for sid, p in unprotected[:-self.cache_retain]:
            try:
                p.unlink()
                log.info("evicted cached shard %d", sid)
            except OSError as e:
                log.warning("evict failed for %s: %r", p, e)

    # ---- lifecycle -------------------------------------------------------

    def close(self) -> None:
        self._stop_prefetch.set()
        for s in self.active_shards:
            try:
                del s.mmap
            except Exception:
                pass
        self.active_shards.clear()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
