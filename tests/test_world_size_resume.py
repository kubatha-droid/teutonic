"""Tests for world-size-change resume primitives.

Covers the 5 cherry-picked items from the Layer 1 refactor:
    1. synthesize_rank_rng(base_seed, rank) in checkpoint.py
    2. derive_rank_positions(global_seq_idx, rank, world_size, count)
       in shard_loader.py
    3. global_seq_idx field persisted in shard_loader.get_state() as the
       primary loader cursor; per-rank positions derived at load, not saved
    4. base_seed persistence in save_checkpoint + rank-keyed RNG restore
       in load_latest_checkpoint
    5. --warmup-tokens CLI flag (via source presence check — full CLI
       parsing is exercised by test_train_loop_contract.py)

Plus the extended matrix: parameterized tests over 8 world-size transition
pairs, chained multi-transition test, and verification that the load path
uses rank-keyed logic rather than positional indexing.

All CPU. No GPU. No distributed init.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pytest
import torch

from checkpoint import (
    _restore_rank_rng,
    synthesize_rank_rng,
)
from shard_loader import derive_rank_positions


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _saved_rng_for_rank(marker: int) -> dict:
    """A distinctive 'saved' RNG entry. Not a real torch state — just a
    sentinel dict we can identify later to confirm bit-identical restore."""
    return {
        "cpu": torch.tensor([marker % 256], dtype=torch.uint8),
        "cuda": None,
        "numpy": ["sentinel", marker],
    }


def _rng_state_equal(a: dict, b: dict) -> bool:
    if isinstance(a["cpu"], torch.Tensor) and isinstance(b["cpu"], torch.Tensor):
        if not torch.equal(a["cpu"], b["cpu"]):
            return False
    elif a["cpu"] != b["cpu"]:
        return False
    if a["cuda"] != b["cuda"]:
        return False
    # numpy states can be mixed types; compare via repr to avoid ndarray issues
    if repr(a["numpy"]) != repr(b["numpy"]):
        return False
    return True


# --------------------------------------------------------------------------
# synthesize_rank_rng — core unit tests
# --------------------------------------------------------------------------

def test_synthesize_rank_rng_deterministic():
    s1 = synthesize_rank_rng(42, rank=2)
    s2 = synthesize_rank_rng(42, rank=2)
    assert torch.equal(s1["cpu"], s2["cpu"])
    assert s1["cuda"] == s2["cuda"]
    # numpy state roundtrip via repr to sidestep ndarray != issues
    assert repr(s1["numpy"]) == repr(s2["numpy"])


def test_synthesize_rank_rng_differs_across_ranks():
    a = synthesize_rank_rng(42, rank=2)
    b = synthesize_rank_rng(42, rank=3)
    assert not torch.equal(a["cpu"], b["cpu"])


def test_synthesize_rank_rng_differs_across_seeds():
    a = synthesize_rank_rng(42, rank=0)
    b = synthesize_rank_rng(43, rank=0)
    assert not torch.equal(a["cpu"], b["cpu"])


def test_synthesize_rank_rng_eight_ranks_distinct():
    states = [synthesize_rank_rng(42, r) for r in range(8)]
    for i in range(8):
        for j in range(i + 1, 8):
            assert not torch.equal(states[i]["cpu"], states[j]["cpu"]), (
                f"ranks {i} and {j} collide"
            )


def test_synthesize_rank_rng_shape_matches_save_format():
    s = synthesize_rank_rng(42, rank=5)
    assert set(s.keys()) == {"cpu", "cuda", "numpy"}
    assert isinstance(s["cpu"], torch.Tensor)
    assert s["cuda"] is None
    assert isinstance(s["numpy"], list)
    assert len(s["numpy"]) == 5  # ('MT19937', ndarray, pos, has_gauss, cached_gauss)


# --------------------------------------------------------------------------
# derive_rank_positions — core unit tests
# --------------------------------------------------------------------------

def test_derive_positions_ws2_rank0():
    assert derive_rank_positions(200, rank=0, world_size=2, count=3) == [200, 202, 204]


def test_derive_positions_ws2_rank1():
    assert derive_rank_positions(200, rank=1, world_size=2, count=3) == [201, 203, 205]


def test_derive_positions_ws8_stride_and_start():
    assert derive_rank_positions(200, rank=0, world_size=8, count=3) == [200, 208, 216]
    assert derive_rank_positions(200, rank=7, world_size=8, count=3) == [207, 215, 223]


def test_derive_positions_rejects_bad_args():
    with pytest.raises(ValueError):
        derive_rank_positions(0, rank=0, world_size=0, count=1)
    with pytest.raises(ValueError):
        derive_rank_positions(0, rank=5, world_size=2, count=1)
    with pytest.raises(ValueError):
        derive_rank_positions(0, rank=0, world_size=2, count=-1)


def test_derive_positions_empty_count_returns_empty():
    assert derive_rank_positions(0, rank=0, world_size=2, count=0) == []


# --------------------------------------------------------------------------
# Parameterized world-size pairs for RNG load path
# --------------------------------------------------------------------------

WORLD_SIZE_PAIRS = [
    (2, 8), (8, 2),
    (2, 4), (4, 2),
    (4, 8), (8, 4),
    (2, 1), (1, 2),
]


@pytest.mark.parametrize("saved,target", WORLD_SIZE_PAIRS)
def test_rng_load_path_parameterized(saved: int, target: int):
    """For every (saved_world, target_world) pair:
      - Ranks < min(saved, target): restored bit-identically from saved list
      - Ranks in [saved, target): synthesized deterministically (scale-up)
      - Ranks in [target, saved): silently discarded (scale-down)
    Uses _restore_rank_rng directly (the helper the load path calls)."""
    base_seed = 424242
    saved_all_rng = [_saved_rng_for_rank(r) for r in range(saved)]

    # Restore for every rank in the target world.
    restored = [
        _restore_rank_rng(saved_all_rng, r, base_seed)
        for r in range(target)
    ]

    shared = min(saved, target)

    # Ranks within the shared range must match saved bit-for-bit.
    for r in range(shared):
        assert _rng_state_equal(restored[r], saved_all_rng[r]), (
            f"pair (saved={saved}, target={target}) rank {r}: saved mismatch"
        )

    # Ranks beyond saved range (scale-up only): must equal synthesize output.
    for r in range(saved, target):
        expected = synthesize_rank_rng(base_seed, r)
        assert torch.equal(restored[r]["cpu"], expected["cpu"]), (
            f"pair (saved={saved}, target={target}) rank {r}: not synthesized"
        )

    # Scale-down: saved entries at rank >= target are untouched on our side
    # (we just didn't ask for them). No error should have been raised.
    assert len(restored) == target


@pytest.mark.parametrize("saved,target", WORLD_SIZE_PAIRS)
def test_rng_load_path_uses_rank_keyed_lookup(saved: int, target: int):
    """Confirm the restore logic keys by rank index, not by positional offset.
    If a saved entry at a rank is distinctive, restoring at that same rank
    must retrieve THAT entry — not a sibling."""
    base_seed = 1234
    saved_all_rng = [_saved_rng_for_rank(r * 100 + 7) for r in range(saved)]

    # Every rank within the shared range should see its own distinctive marker.
    for r in range(min(saved, target)):
        rng = _restore_rank_rng(saved_all_rng, r, base_seed)
        assert rng["numpy"][1] == r * 100 + 7, (
            f"rank {r} restored wrong entry (got marker {rng['numpy'][1]})"
        )


def test_rng_load_path_requires_base_seed_for_scale_up():
    """Scale-up with no base_seed available: must raise rather than silently
    misbehaving."""
    saved_all_rng = [_saved_rng_for_rank(0), _saved_rng_for_rank(1)]  # saved=2
    # Rank 2 needs synthesis; base_seed=None => cannot synthesize.
    with pytest.raises(RuntimeError, match="base_seed"):
        _restore_rank_rng(saved_all_rng, rank=2, base_seed=None)


def test_rng_load_path_scale_down_no_error_on_unused_ranks():
    """Scale-down: saved entries beyond target are simply never requested.
    The load path touches only ranks [0, target). No exception."""
    saved_all_rng = [_saved_rng_for_rank(r) for r in range(8)]
    for r in range(2):  # target=2
        rng = _restore_rank_rng(saved_all_rng, r, base_seed=99)
        # Should get saved[r], not synthesized.
        assert rng["numpy"][1] == r


# --------------------------------------------------------------------------
# Parameterized dataloader position redistribution
# --------------------------------------------------------------------------

WORLD_SIZES = [1, 2, 4, 8]


@pytest.mark.parametrize("world_size", WORLD_SIZES)
def test_derive_positions_distinct_across_ranks(world_size: int):
    """At any world_size, all ranks produce disjoint position sequences."""
    global_seq_idx = 500
    per_rank = 50
    all_positions: set[int] = set()
    for r in range(world_size):
        ps = derive_rank_positions(global_seq_idx, r, world_size, per_rank)
        for p in ps:
            assert p not in all_positions, (
                f"ws={world_size} rank {r} position {p} collides"
            )
            all_positions.add(p)
    assert len(all_positions) == world_size * per_rank


@pytest.mark.parametrize("world_size", WORLD_SIZES)
def test_derive_positions_contiguous_starting_at_global_seq_idx(world_size: int):
    """The union of all ranks' first position covers the contiguous range
    [global_seq_idx, global_seq_idx + world_size)."""
    global_seq_idx = 500
    firsts = {
        derive_rank_positions(global_seq_idx, r, world_size, 1)[0]
        for r in range(world_size)
    }
    expected = set(range(global_seq_idx, global_seq_idx + world_size))
    assert firsts == expected


def test_derive_positions_cross_world_size_cover_same_sequences():
    """At the same global_seq_idx, the union of all ranks' first N positions
    must cover the same sequences regardless of world_size — just partitioned
    differently. Tests ws=2, ws=4, ws=8 all cover [500, 500 + 2*N | 4*N | 8*N)
    which are different-sized ranges. The invariant to test is weaker: the
    FIRST world_size positions are always [global_seq_idx, global_seq_idx+world_size)."""
    global_seq_idx = 500
    # Same target number of TOTAL sequences across ranks.
    target_total = 32
    for world_size in WORLD_SIZES:
        per_rank = target_total // world_size
        all_positions: set[int] = set()
        for r in range(world_size):
            for p in derive_rank_positions(global_seq_idx, r, world_size, per_rank):
                all_positions.add(p)
        # Expect contiguous [global_seq_idx, global_seq_idx + target_total)
        expected = set(range(global_seq_idx, global_seq_idx + target_total))
        assert all_positions == expected, (
            f"world_size={world_size}: got {sorted(all_positions)[:5]}..., "
            f"expected {sorted(expected)[:5]}..."
        )


# --------------------------------------------------------------------------
# Multi-transition chain: 2 -> 8 -> 4 -> 8 -> 2
# --------------------------------------------------------------------------

def test_chain_transitions_monotonic_progress():
    """Simulate 5 load calls with shifting world_size. After each 'save +
    reload' cycle, global_seq_idx and tokens_consumed advance monotonically.
    The primitives must tolerate the round-trip without losing or corrupting
    state."""
    world_sizes = [2, 8, 4, 8, 2]
    base_seed = 77

    # Initial state at world_size=2.
    global_seq_idx = 0
    tokens_consumed = 0

    # Fake per-shard count: at each "training window" we advance tokens_consumed
    # and global_seq_idx.
    history_gsi: list[int] = []
    history_tok: list[int] = []

    prev_ws: Optional[int] = None
    for ws in world_sizes:
        if prev_ws is not None:
            # Transition: verify derive_rank_positions gives disjoint positions
            # at the NEW world_size, starting from the current global_seq_idx.
            all_positions: set[int] = set()
            for r in range(ws):
                ps = derive_rank_positions(global_seq_idx, r, ws, count=5)
                for p in ps:
                    assert p not in all_positions
                    all_positions.add(p)
            assert len(all_positions) == ws * 5

            # Verify RNG extension/reduction works across the transition.
            # Build a saved all_rng list at prev_ws, restore at ws.
            saved = [_saved_rng_for_rank(r) for r in range(prev_ws)]
            for r in range(ws):
                rng = _restore_rank_rng(saved, r, base_seed)
                if r < prev_ws:
                    assert rng["numpy"][1] == r  # bit-identical saved
                # else: synthesized; just ensure no error above

        # Simulate training for N "global" sequences consumed.
        # At ws, one "training step" consumes ws × mb × ga sequences
        # (simplified: just ws for the test).
        sim_sequences = 100
        sim_tokens = sim_sequences * 2048  # seq_len
        global_seq_idx += sim_sequences
        tokens_consumed += sim_tokens

        history_gsi.append(global_seq_idx)
        history_tok.append(tokens_consumed)
        prev_ws = ws

    # Monotonic increase in both.
    assert history_gsi == sorted(history_gsi)
    assert len(set(history_gsi)) == len(history_gsi)  # strictly increasing
    assert history_tok == sorted(history_tok)
    assert len(set(history_tok)) == len(history_tok)


# --------------------------------------------------------------------------
# base_seed save/load roundtrip via real save_checkpoint (no model loads)
# --------------------------------------------------------------------------

class _FakeLoader:
    """Minimal stub satisfying InterleavedShardLoader's save/restore API.
    No actual shard I/O."""
    def __init__(self, state: Optional[dict] = None):
        self._state = state or {
            "next_playlist_idx": 0,
            "next_spare_idx": 0,
            "total_sequences_yielded": 0,
            "rr_cursor": 0,
            "active_shards": [],
        }

    def get_state(self) -> dict:
        return dict(self._state)

    def restore_state(self, state: dict) -> None:
        self._state = dict(state)


def _make_tiny_model_and_opt():
    m = torch.nn.Linear(4, 4)
    o = torch.optim.AdamW(m.parameters(), lr=1e-4)
    # Populate optimizer state with one step.
    m(torch.randn(1, 4)).sum().backward()
    o.step()
    o.zero_grad(set_to_none=True)
    return m, o


def test_base_seed_roundtrip(tmp_path):
    from checkpoint import load_latest_checkpoint, save_checkpoint

    model, opt = _make_tiny_model_and_opt()
    loader = _FakeLoader()
    save_checkpoint(tmp_path, step=42, model=model, optimizer=opt,
                    scheduler_state=42, loader=loader,
                    rank=0, world_size=1,
                    tokens_consumed=1_000_000,
                    base_seed=12345)

    model2, opt2 = _make_tiny_model_and_opt()
    loader2 = _FakeLoader()
    step, tokens, bs = load_latest_checkpoint(
        tmp_path, model2, opt2, loader2,
        rank=0, world_size=1, device=torch.device("cpu"),
    )
    assert step == 42
    assert tokens == 1_000_000
    assert bs == 12345


def test_base_seed_legacy_fallback(tmp_path):
    """Legacy ckpt without base_seed: load returns None; caller can fall back
    to CLI --seed using base_seed_fallback."""
    from checkpoint import load_latest_checkpoint, save_checkpoint

    model, opt = _make_tiny_model_and_opt()
    loader = _FakeLoader()
    # Save WITHOUT base_seed (older caller signature).
    save_checkpoint(tmp_path, step=42, model=model, optimizer=opt,
                    scheduler_state=42, loader=loader,
                    rank=0, world_size=1,
                    tokens_consumed=1_000_000)

    model2, opt2 = _make_tiny_model_and_opt()
    loader2 = _FakeLoader()
    step, tokens, bs = load_latest_checkpoint(
        tmp_path, model2, opt2, loader2,
        rank=0, world_size=1, device=torch.device("cpu"),
        base_seed_fallback=9999,
    )
    assert step == 42
    assert tokens == 1_000_000
    # base_seed was not in the saved ckpt — fallback applied.
    assert bs == 9999


def test_world_size_up_without_base_seed_fails_loud(tmp_path):
    """Scale-up (world_size=1 -> world_size=4) with NO base_seed available:
    the load path must raise rather than silently picking a wrong seed.

    Tested at rank=0 because in non-distributed mode ranks > 0 short-circuit
    without loading the ckpt; the guard runs at rank 0. In real distributed
    usage all ranks reach the guard after the ckpt-path broadcast."""
    from checkpoint import load_latest_checkpoint, save_checkpoint

    model, opt = _make_tiny_model_and_opt()
    loader = _FakeLoader()
    save_checkpoint(tmp_path, step=1, model=model, optimizer=opt,
                    scheduler_state=1, loader=loader,
                    rank=0, world_size=1,
                    tokens_consumed=100)  # no base_seed

    model2, opt2 = _make_tiny_model_and_opt()
    loader2 = _FakeLoader()
    # world_size=4 > saved_world_size=1 ⇒ scale-up ⇒ base_seed required.
    # Neither ckpt nor base_seed_fallback provides one ⇒ RuntimeError.
    with pytest.raises(RuntimeError, match="base_seed"):
        load_latest_checkpoint(
            tmp_path, model2, opt2, loader2,
            rank=0, world_size=4, device=torch.device("cpu"),
            base_seed_fallback=None,
        )


# --------------------------------------------------------------------------
# shard_loader state: primary = global_seq_idx, no per-rank positions
# --------------------------------------------------------------------------

def test_get_state_persists_global_seq_idx_not_position_in_perm():
    """The on-disk format must carry global_seq_idx as the primary cursor
    and NOT include per-rank position_in_perm — those are derived at load
    time from global_seq_idx + current world_size."""
    from shard_loader import InterleavedShardLoader, ShardPlaylist, ActiveShard

    # Build a minimal loader without running shard I/O.
    pl = ShardPlaylist.__new__(ShardPlaylist)
    pl.shard_order = [10, 20]
    pl.n_training_shards = 1
    pl.n_spare_shards = 1
    loader = InterleavedShardLoader.__new__(InterleavedShardLoader)
    loader.playlist = pl
    loader.next_playlist_idx = 0
    loader.next_spare_idx = 0
    loader.total_sequences_yielded = 0
    loader.rr_cursor = 0
    loader.world_size = 2
    # Fake one active shard.
    class _Stub:
        shard_id = 10
        playlist_idx = 0
        visit_number = 0
        position_in_perm = 50  # at ws=2 => global_seq_idx should be 100
    loader.active_shards = [_Stub()]

    state = loader.get_state()
    assert "world_size_at_save" in state
    assert state["world_size_at_save"] == 2
    entry = state["active_shards"][0]
    assert "global_seq_idx" in entry
    assert entry["global_seq_idx"] == 100
    assert "position_in_perm" not in entry, (
        "per-rank position_in_perm must NOT be in saved state; positions "
        "are derived at load from global_seq_idx + current world_size"
    )


def test_restore_state_derives_position_from_global_seq_idx(tmp_path):
    """After restore, each active_shard's position_in_perm equals
    global_seq_idx // current_world_size. Tested at ws=2 and ws=4 from a
    saved state with global_seq_idx=100."""
    from shard_loader import InterleavedShardLoader
    # Build a target loader (world_size=2) and feed it a state with gsi=100
    loader = InterleavedShardLoader.__new__(InterleavedShardLoader)
    loader.world_size = 2
    loader.active_shards = []

    # Monkey-patch _materialize to avoid real shard I/O.
    class _FakeShard:
        def __init__(self, shard_id, playlist_idx, visit_number):
            self.shard_id = shard_id
            self.playlist_idx = playlist_idx
            self.visit_number = visit_number
            self.position_in_perm = 0
            self.mmap = None  # satisfies del check
    loader._materialize = lambda sid, pi, vn: _FakeShard(sid, pi, vn)

    saved_state = {
        "next_playlist_idx": 1,
        "next_spare_idx": 0,
        "total_sequences_yielded": 100,
        "rr_cursor": 0,
        "world_size_at_save": 2,  # doesn't affect derivation when gsi present
        "active_shards": [
            {"shard_id": 10, "playlist_idx": 0, "visit_number": 0,
             "global_seq_idx": 100},
        ],
    }
    loader.restore_state(saved_state)
    # At ws=2: position_in_perm = 100 // 2 = 50
    assert loader.active_shards[0].position_in_perm == 50

    # Now restore the SAME state onto a ws=4 loader.
    loader.world_size = 4
    loader.active_shards = []
    loader.restore_state(saved_state)
    # At ws=4: position_in_perm = 100 // 4 = 25
    assert loader.active_shards[0].position_in_perm == 25


def test_restore_state_legacy_position_in_perm_format(tmp_path):
    """Legacy on-disk format (pre-cherry-pick): active_shards entries have
    position_in_perm instead of global_seq_idx. Restore must recompute
    global_seq_idx = position_in_perm * saved_ws and proceed."""
    from shard_loader import InterleavedShardLoader

    loader = InterleavedShardLoader.__new__(InterleavedShardLoader)
    loader.world_size = 4  # NEW world size
    loader.active_shards = []

    class _FakeShard:
        def __init__(self, shard_id, playlist_idx, visit_number):
            self.shard_id = shard_id
            self.playlist_idx = playlist_idx
            self.visit_number = visit_number
            self.position_in_perm = 0
            self.mmap = None
    loader._materialize = lambda sid, pi, vn: _FakeShard(sid, pi, vn)

    # Legacy: saved at ws=2 with position_in_perm=50 ⇒ global_seq_idx=100.
    legacy_state = {
        "next_playlist_idx": 1,
        "next_spare_idx": 0,
        "total_sequences_yielded": 100,
        "rr_cursor": 0,
        "world_size_at_save": 2,  # legacy may carry this or not
        "active_shards": [
            {"shard_id": 10, "playlist_idx": 0, "visit_number": 0,
             "position_in_perm": 50},
        ],
    }
    loader.restore_state(legacy_state)
    # Recompute: gsi = 50 * 2 = 100; at new ws=4, pip = 100 // 4 = 25.
    assert loader.active_shards[0].position_in_perm == 25


# --------------------------------------------------------------------------
# --warmup-tokens CLI flag present
# --------------------------------------------------------------------------

def test_warmup_tokens_flag_present_in_train_v1():
    src = (Path(__file__).resolve().parent.parent / "train_v1.py").read_text()
    assert "--warmup-tokens" in src
    assert "args.warmup_tokens" in src
