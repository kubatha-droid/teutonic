"""Unit + integration tests for shard_loader.

Run unit tests only:
    pytest tests/test_shard_loader.py -v -k "not integration"

Run integration tests (downloads ~1.3-3 GB from S3):
    pytest tests/test_shard_loader.py -v -k "integration"
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import requests
import torch

from shard_loader import (
    FORBIDDEN_TRAINING_TOKEN_IDS,
    MANIFEST_URL,
    InterleavedShardLoader,
    ShardPlaylist,
    _shard_id_from_key,
    fetch_manifest,
    get_seq_perm,
)


# ==========================================================================
# Unit tests — get_seq_perm determinism
# ==========================================================================

def test_get_seq_perm_deterministic():
    assert np.array_equal(
        get_seq_perm(47, 0, 1000),
        get_seq_perm(47, 0, 1000),
    )


def test_get_seq_perm_differs_by_shard():
    assert not np.array_equal(
        get_seq_perm(47, 0, 1000),
        get_seq_perm(48, 0, 1000),
    )


def test_get_seq_perm_differs_by_visit():
    assert not np.array_equal(
        get_seq_perm(47, 0, 1000),
        get_seq_perm(47, 1, 1000),
    )


def test_get_seq_perm_is_valid_permutation():
    perm = get_seq_perm(47, 0, 1000)
    assert perm.shape == (1000,)
    assert sorted(perm.tolist()) == list(range(1000))


def test_get_seq_perm_source_uses_sha256_not_hash():
    """Static check: the implementation must not accidentally call Python's
    built-in hash() (salted per-process since 3.3, breaks resume)."""
    import ast
    import inspect

    import shard_loader

    src = inspect.getsource(shard_loader.get_seq_perm)
    assert "sha256" in src, "get_seq_perm should reference sha256"
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "hash", (
                "get_seq_perm must not call built-in hash() "
                "(salted per-process, breaks resume determinism)"
            )


# ==========================================================================
# Unit tests — ShardPlaylist
# ==========================================================================

def _synthetic_manifest(n_shards: int = 100, tokens_per: int = 500_000_000) -> dict:
    """Synthetic manifest mimicking the v2 layout for offline testing."""
    return {
        "version": "v2-synthetic",
        "shards": [
            {
                "key": f"dataset/v2/shards/shard_{i:06d}.npy",
                "n_tokens": tokens_per,
                "size_bytes": tokens_per * 4,
                "sha256": hashlib.sha256(f"synthetic-{i}".encode()).hexdigest(),
            }
            for i in range(n_shards)
        ],
    }


def _mixed_synthetic_manifest() -> dict:
    """Manifest with mixed shard sizes (matches real v2 layout)."""
    m = {"shards": []}
    for i in range(200):
        # Alternate between "full" (2^29) and "short" (~340M) shards.
        ntok = 536_870_912 if i % 2 == 0 else 340_439_040
        m["shards"].append({
            "key": f"dataset/v2/shards/shard_{i:06d}.npy",
            "n_tokens": ntok,
            "size_bytes": ntok * 4,
            "sha256": hashlib.sha256(f"mixed-{i}".encode()).hexdigest(),
        })
    return m


def test_shard_id_from_key():
    assert _shard_id_from_key("dataset/v2/shards/shard_000047.npy") == 47
    assert _shard_id_from_key("shard_001998.npy") == 1998


def test_playlist_deterministic_with_synthetic_manifest():
    m = _synthetic_manifest(100)
    exclude = {5, 10, 20}
    p1 = ShardPlaylist.generate(
        m, exclude, target_tokens=5_000_000_000, n_spare_shards=3, seed=42,
    )
    p2 = ShardPlaylist.generate(
        m, exclude, target_tokens=5_000_000_000, n_spare_shards=3, seed=42,
    )
    assert p1.shard_order == p2.shard_order
    assert p1.n_training_shards == p2.n_training_shards
    assert p1.actual_tokens == p2.actual_tokens


def test_playlist_excludes_reserved_ids():
    m = _synthetic_manifest(100)
    exclude = {5, 10, 20, 50, 99}
    p = ShardPlaylist.generate(
        m, exclude, target_tokens=5_000_000_000, n_spare_shards=3, seed=42,
    )
    for sid in p.shard_order:
        assert sid not in exclude
    assert p.excluded_ids == sorted(exclude)


def test_playlist_hits_target_tightly():
    """n_training_shards must be the minimum number such that cumulative >= target."""
    m = _synthetic_manifest(100, tokens_per=500_000_000)
    p = ShardPlaylist.generate(
        m, set(), target_tokens=5_000_000_000, n_spare_shards=3, seed=42,
    )
    training_ids = p.shard_order[: p.n_training_shards]
    cum = sum(p.shard_token_counts[sid] for sid in training_ids)
    assert cum >= 5_000_000_000
    # Dropping the last training shard must fall short of the target.
    cum_minus_one = sum(p.shard_token_counts[sid] for sid in training_ids[:-1])
    assert cum_minus_one < 5_000_000_000


def test_playlist_independent_of_manifest_order():
    """Playlist must depend only on (seed, eligible IDs), NOT on the order
    in which the manifest enumerates shards. Upstream ingest order is not
    stable across re-ingests, so relying on it would break reproducibility."""
    import random

    m_sorted = _synthetic_manifest(100)
    # Shuffle manifest order with a seed unrelated to the playlist seed.
    shuffled_shards = list(m_sorted["shards"])
    random.Random(999).shuffle(shuffled_shards)
    m_shuffled = {"shards": shuffled_shards}
    # Confirm actually shuffled (not accidentally same order).
    first_sorted = [s["key"] for s in m_sorted["shards"][:10]]
    first_shuffled = [s["key"] for s in m_shuffled["shards"][:10]]
    assert first_sorted != first_shuffled

    exclude = {5, 10, 20}
    p1 = ShardPlaylist.generate(
        m_sorted, exclude, target_tokens=5_000_000_000, n_spare_shards=3, seed=42,
    )
    p2 = ShardPlaylist.generate(
        m_shuffled, exclude, target_tokens=5_000_000_000, n_spare_shards=3, seed=42,
    )
    assert p1.shard_order == p2.shard_order
    assert p1.n_training_shards == p2.n_training_shards


def test_playlist_different_seeds_differ():
    m = _synthetic_manifest(100)
    p1 = ShardPlaylist.generate(
        m, set(), target_tokens=5_000_000_000, n_spare_shards=3, seed=42,
    )
    p2 = ShardPlaylist.generate(
        m, set(), target_tokens=5_000_000_000, n_spare_shards=3, seed=43,
    )
    assert p1.shard_order != p2.shard_order


def test_playlist_save_load_roundtrip(tmp_path):
    m = _mixed_synthetic_manifest()
    p_orig = ShardPlaylist.generate(
        m, {5, 10}, target_tokens=5_000_000_000, n_spare_shards=3, seed=42,
    )
    path = tmp_path / "shard_order.json"
    p_orig.save(str(path))
    p_loaded = ShardPlaylist.load(str(path))
    assert p_loaded.shard_order == p_orig.shard_order
    assert p_loaded.n_training_shards == p_orig.n_training_shards
    assert p_loaded.n_spare_shards == p_orig.n_spare_shards
    assert p_loaded.shard_token_counts == p_orig.shard_token_counts
    assert p_loaded.actual_tokens == p_orig.actual_tokens
    assert p_loaded.seed == p_orig.seed


def test_playlist_shard_at_and_spare_at():
    m = _synthetic_manifest(50)
    p = ShardPlaylist.generate(
        m, set(), target_tokens=1_000_000_000, n_spare_shards=3, seed=42,
    )
    # Training indices are valid.
    _ = p.shard_at(0)
    _ = p.shard_at(p.n_training_shards - 1)
    with pytest.raises(IndexError):
        p.shard_at(p.n_training_shards)
    with pytest.raises(IndexError):
        p.shard_at(-1)

    # Spares map to the tail of shard_order.
    assert p.spare_at(0) == p.shard_order[p.n_training_shards]
    assert p.spare_at(2) == p.shard_order[p.n_training_shards + 2]
    with pytest.raises(IndexError):
        p.spare_at(3)


def test_playlist_json_format(tmp_path):
    """Verify the on-disk JSON matches the spec'd structure."""
    m = _synthetic_manifest(50)
    p = ShardPlaylist.generate(
        m, {5}, target_tokens=1_000_000_000, n_spare_shards=3, seed=42,
        output_path=str(tmp_path / "playlist.json"),
    )
    data = json.loads((tmp_path / "playlist.json").read_text())
    expected_keys = {
        "seed", "target_tokens", "actual_tokens",
        "n_training_shards", "n_spare_shards",
        "excluded_ids", "shard_order", "shard_token_counts", "generated_at",
    }
    assert set(data.keys()) == expected_keys
    assert data["seed"] == 42
    assert data["n_spare_shards"] == 3
    assert 5 in data["excluded_ids"]
    # shard_token_counts keys are stringified in JSON.
    assert all(isinstance(k, str) for k in data["shard_token_counts"].keys())


def test_playlist_raises_when_target_too_large():
    """If target > sum of eligible n_tokens, generate must raise."""
    m = _synthetic_manifest(10, tokens_per=100_000_000)  # only 1B total
    with pytest.raises(ValueError, match="< target"):
        ShardPlaylist.generate(
            m, set(), target_tokens=10_000_000_000, n_spare_shards=1, seed=42,
        )


def test_playlist_raises_when_not_enough_for_spares():
    """If eligible < n_training + n_spare, generate must raise."""
    m = _synthetic_manifest(5, tokens_per=500_000_000)  # 2.5B total
    with pytest.raises(ValueError, match="Not enough"):
        ShardPlaylist.generate(
            m, set(), target_tokens=2_000_000_000, n_spare_shards=20, seed=42,
        )


# ==========================================================================
# Unit tests — per-rank offsetting math (Option A: seq_perm[r::world_size])
# ==========================================================================

def test_per_rank_offsetting_no_overlap_between_ranks():
    """Synthetic check that rank r's stride through seq_perm is disjoint
    from other ranks' and collectively covers the full shard."""
    perm = get_seq_perm(47, 0, 1000)
    world_size = 4
    draws_by_rank = {r: set(perm[r::world_size].tolist()) for r in range(world_size)}
    # No overlap.
    for r1 in range(world_size):
        for r2 in range(r1 + 1, world_size):
            assert draws_by_rank[r1].isdisjoint(draws_by_rank[r2]), (
                f"ranks {r1} and {r2} overlap"
            )
    # Union covers [0, n_seqs).
    union = set()
    for r in range(world_size):
        union |= draws_by_rank[r]
    assert union == set(range(1000))


def test_download_tmp_path_is_per_rank(tmp_path):
    """Regression test for the shard-download race: two DDP ranks share
    cache_dir, must use disjoint .downloading.* tmp paths so that rank A's
    os.replace(tmp, final) cannot alias the inode rank B still has open.

    We build two InterleavedShardLoader instances (rank 0 and rank 1) with
    the same cache_dir, bypass prefetch, and verify:
      1. _tmp_download_path differs across ranks for the same shard_id
      2. Neither tmp path collides with the final path
      3. Writing to each tmp + renaming ONE does not affect the other's file
    """
    # Synthetic playlist with a single fake shard so __init__ does not hit
    # the network. We then never call _download_shard — just construct the
    # loaders and exercise path helpers.
    manifest = {
        "shards": [
            {"key": f"dataset/v2/shards/shard_{i:06d}.npy",
             "n_tokens": 10_000_000,
             "size_bytes": 10_000_000 * 4,
             "sha256": hashlib.sha256(f"tmp-race-{i}".encode()).hexdigest()}
            for i in range(5)
        ],
    }

    playlist = ShardPlaylist(
        shard_order=[0, 1, 2, 3, 4],
        n_training_shards=3,
        n_spare_shards=2,
        shard_token_counts={i: 10_000_000 for i in range(5)},
        seed=42, target_tokens=20_000_000,
        actual_tokens=20_000_000,
        excluded_ids=[],
        generated_at="race-test",
    )
    cache = tmp_path / "cache"

    def _make_loader(rank):
        # We can't construct a real loader without mmap'ing real shards,
        # so monkey-patch _load_next_shard_into_pool to no-op.
        loader = InterleavedShardLoader.__new__(InterleavedShardLoader)
        loader.playlist = playlist
        loader.cache_dir = cache
        cache.mkdir(parents=True, exist_ok=True)
        loader.rank = rank
        loader.world_size = 2
        return loader

    l0 = _make_loader(0)
    l1 = _make_loader(1)

    shard_id = 47
    tmp0 = l0._tmp_download_path(shard_id)
    tmp1 = l1._tmp_download_path(shard_id)
    final = l0._shard_path(shard_id)

    assert tmp0 != tmp1, "two ranks must use distinct tmp paths"
    assert tmp0 != final and tmp1 != final
    assert "r0" in tmp0.name and "r1" in tmp1.name
    assert tmp0.parent == tmp1.parent == cache

    # Simulate the race: both ranks "write" their tmp, rank 0 finishes
    # first and renames to final. Rank 1's tmp MUST still be a separate
    # file afterwards (no inode aliasing).
    tmp0.write_bytes(b"rank0-bytes")
    tmp1.write_bytes(b"rank1-bytes")
    os.replace(tmp0, final)  # rank 0's rename wins
    # Rank 1's tmp is a different inode — it still exists with its content.
    assert tmp1.exists()
    assert tmp1.read_bytes() == b"rank1-bytes"
    assert final.read_bytes() == b"rank0-bytes"
    # And rank 1 can safely rename on top of final (os.replace overwrites)
    # without breaking rank 0's already-closed write.
    os.replace(tmp1, final)
    assert final.read_bytes() == b"rank1-bytes"
    assert not tmp1.exists()


def test_active_shard_exhaustion_matches_rank_stride():
    """Verify ActiveShard.exhausted() math: rank r consumes ceil((n - r)/ws)
    sequences, exhausted when position_in_perm * ws + r >= n_seqs."""
    from shard_loader import ActiveShard

    shard = ActiveShard(
        shard_id=0, playlist_idx=0, visit_number=0,
        n_seqs=10, seq_perm=np.arange(10),
        position_in_perm=0,
        mmap=np.zeros(0),  # unused for this test
    )
    # rank 0, world 2 — consumes 5 seqs (positions 0, 1, 2, 3, 4).
    assert not shard.exhausted(rank=0, world_size=2)
    shard.position_in_perm = 4
    assert not shard.exhausted(rank=0, world_size=2)  # 4*2+0=8 < 10
    shard.position_in_perm = 5
    assert shard.exhausted(rank=0, world_size=2)     # 5*2+0=10 >= 10
    # rank 1, world 2 — positions 1, 3, 5, 7, 9.
    shard.position_in_perm = 4
    assert not shard.exhausted(rank=1, world_size=2)  # 4*2+1=9 < 10
    shard.position_in_perm = 5
    assert shard.exhausted(rank=1, world_size=2)     # 5*2+1=11 >= 10


# ==========================================================================
# Integration tests — real shards from S3
#
# Marked with @pytest.mark.integration AND named with "integration" so both
# -k "integration" / -k "not integration" and -m filtering select correctly.
# ==========================================================================

@pytest.fixture(scope="module")
def real_manifest():
    """Fetch the live manifest from S3 once per test module.
    Uses fetch_manifest() which retries on transient Hippius timeouts."""
    return fetch_manifest(MANIFEST_URL, max_attempts=5)


@pytest.fixture(scope="module")
def small_shard_ids(real_manifest):
    """Return IDs of the 2 smallest real shards (minimizes network in tests)."""
    small = sorted(real_manifest["shards"], key=lambda s: s["n_tokens"])[:2]
    return [_shard_id_from_key(s["key"]) for s in small]


@pytest.fixture(scope="module")
def integration_cache(tmp_path_factory):
    """Shared cache dir across all integration tests so downloads happen once."""
    return tmp_path_factory.mktemp("shard_cache_integration")


def _make_small_playlist(real_manifest, shard_ids):
    """Build a minimal ShardPlaylist using real manifest entries so that
    download + checksum paths exercise real data."""
    by_id = {_shard_id_from_key(s["key"]): s for s in real_manifest["shards"]}
    # Training = shard_ids, one spare = first training shard (unused unless test
    # intentionally triggers fallback).
    shard_order = list(shard_ids) + [shard_ids[0]]
    return ShardPlaylist(
        shard_order=shard_order,
        n_training_shards=len(shard_ids),
        n_spare_shards=1,
        shard_token_counts={sid: by_id[sid]["n_tokens"] for sid in shard_ids},
        seed=42,
        target_tokens=sum(by_id[sid]["n_tokens"] for sid in shard_ids),
        actual_tokens=sum(by_id[sid]["n_tokens"] for sid in shard_ids),
        excluded_ids=[],
        generated_at="integration-test",
    )


@pytest.mark.integration
def test_integration_shard_download_and_checksum(
    integration_cache, real_manifest, small_shard_ids,
):
    """Download one real shard via the loader and verify the on-disk
    checksum matches the manifest."""
    sid = small_shard_ids[0]
    playlist = _make_small_playlist(real_manifest, [sid])
    loader = InterleavedShardLoader(
        playlist=playlist,
        cache_dir=str(integration_cache),
        manifest=real_manifest,
        seq_len=2048,
        n_concurrent_shards=1,
        prefetch_ahead=0,  # prefetch off for this test
        cache_retain=2,
        rank=0, world_size=1,
        start_prefetch=False,
    )
    try:
        path = loader._shard_path(sid)
        assert path.exists(), f"expected cached shard at {path}"
        # Manifest sha256 vs on-disk sha256.
        by_id = {_shard_id_from_key(s["key"]): s for s in real_manifest["shards"]}
        expected = by_id[sid]["sha256"]
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(8 * 1024 * 1024):
                h.update(chunk)
        assert h.hexdigest() == expected, "cache file checksum != manifest"
    finally:
        loader.close()


@pytest.mark.integration
def test_integration_no_forbidden_tokens_in_real_batches(
    integration_cache, real_manifest, small_shard_ids,
):
    """Draw 100 batches of 8 from 2 real shards; no FORBIDDEN_TRAINING_TOKEN_IDS."""
    playlist = _make_small_playlist(real_manifest, small_shard_ids)
    loader = InterleavedShardLoader(
        playlist=playlist,
        cache_dir=str(integration_cache),
        manifest=real_manifest,
        seq_len=2048,
        n_concurrent_shards=2,
        prefetch_ahead=0,
        cache_retain=2,
        rank=0, world_size=1,
        start_prefetch=False,
    )
    try:
        forbidden = set(FORBIDDEN_TRAINING_TOKEN_IDS)
        for i in range(100):
            batch = loader.next_batch(8)
            assert batch.shape == (8, 2048)
            assert batch.dtype == torch.int64
            uniq = set(np.unique(batch.numpy()).tolist())
            bad = forbidden & uniq
            assert not bad, f"batch {i} contains forbidden token IDs: {sorted(bad)}"
    finally:
        loader.close()


@pytest.mark.integration
def test_integration_state_save_restore_roundtrip(
    integration_cache, real_manifest, small_shard_ids,
):
    """Straight-through 100 batches == 50 + save + new-loader + restore + 50."""
    def make():
        return InterleavedShardLoader(
            playlist=_make_small_playlist(real_manifest, small_shard_ids),
            cache_dir=str(integration_cache),
            manifest=real_manifest,
            seq_len=2048,
            n_concurrent_shards=2,
            prefetch_ahead=0,
            cache_retain=2,
            rank=0, world_size=1,
            start_prefetch=False,
        )

    # Straight-through reference run.
    ref = make()
    try:
        batches_ref = [ref.next_batch(4).numpy().copy() for _ in range(100)]
    finally:
        ref.close()

    # Split run: 50 + save + restore + 50.
    split = make()
    try:
        batches_split_pre = [split.next_batch(4).numpy().copy() for _ in range(50)]
        state = split.get_state()
    finally:
        split.close()

    resumed = make()
    try:
        resumed.restore_state(state)
        batches_split_post = [resumed.next_batch(4).numpy().copy() for _ in range(50)]
    finally:
        resumed.close()

    # Reference batches 0-49 must equal split batches 0-49.
    for i, (a, b) in enumerate(zip(batches_ref[:50], batches_split_pre)):
        assert np.array_equal(a, b), f"pre-save mismatch at batch {i}"
    # Reference batches 50-99 must equal resumed batches 0-49.
    for i, (a, b) in enumerate(zip(batches_ref[50:], batches_split_post)):
        assert np.array_equal(a, b), f"post-restore mismatch at batch {50 + i}"
