"""Checkpoint round-trip parity test.

Catches latent resume bugs that bite on spot-preemption. Compares across
a save/load cycle:
  - logits bit-for-bit on a fixed batch
  - tokens_consumed
  - base_seed
  - optimizer state hash
  - EMA state hash
  - loader state

Two world-size scenarios:
  (A) saved_ws=8, loaded_ws=8 — the normal resume path.
  (B) saved_ws=8, loaded_ws=1 — emergency rank-0-only inspection / scale-down.

Both cases run on CPU without a dist process group; save_checkpoint falls
back to a single-entry all_rng list, which the load path tolerates via
`_restore_rank_rng` (synthesizes states for ranks beyond the saved length
when scaling up from the ws=1 CPU save).
"""

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import numpy as np
import torch
import torch.nn as nn

from checkpoint import load_latest_checkpoint, save_checkpoint
from distill_v1.ema import EmaTracker


class ToyModel(nn.Module):
    def __init__(self, V: int = 64, H: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(V, H)
        self.lin = nn.Linear(H, V)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(self.emb(x))


class FakeLoader:
    def __init__(self) -> None:
        self.state = {"cursor": 0, "shard_id": -1}

    def get_state(self) -> dict:
        return dict(self.state)

    def restore_state(self, s: dict) -> None:
        self.state = dict(s)


def _hash_tensor_dict(d: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(d.keys()):
        v = d[k]
        h.update(k.encode())
        if isinstance(v, torch.Tensor):
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
        else:
            h.update(json.dumps(v, sort_keys=True, default=str).encode())
    return h.hexdigest()


def _optim_hash(opt: torch.optim.Optimizer) -> str:
    sd = opt.state_dict()
    h = hashlib.sha256()
    for pid in sorted(sd["state"].keys()):
        st = sd["state"][pid]
        h.update(str(pid).encode())
        for k in sorted(st.keys()):
            v = st[k]
            h.update(k.encode())
            if isinstance(v, torch.Tensor):
                h.update(v.detach().cpu().contiguous().numpy().tobytes())
            else:
                h.update(str(v).encode())
    # Param groups: strip non-persisted keys (param ids).
    groups = [{kk: vv for kk, vv in g.items() if kk != "params"}
              for g in sd["param_groups"]]
    h.update(json.dumps(groups, sort_keys=True, default=str).encode())
    return h.hexdigest()


def _model_hash(model: nn.Module) -> str:
    return _hash_tensor_dict(dict(model.state_dict()))


def _ema_hash(ema: EmaTracker) -> str:
    return _hash_tensor_dict(ema.state_dict())


def _logits(model: nn.Module) -> torch.Tensor:
    x = torch.arange(32).reshape(2, 16)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        y = model(x)
    if was_training:
        model.train()
    return y


def _populate_and_snapshot():
    """Create a model, take 1 real step, snapshot hashes and state."""
    torch.manual_seed(0)
    np.random.seed(0)
    model = ToyModel()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95),
                            weight_decay=0.01)
    x = torch.arange(32).reshape(2, 16)
    model(x).sum().backward()
    opt.step()
    opt.zero_grad()

    ema = EmaTracker(model, decay=0.9995, device=torch.device("cpu"))
    ema.update(model)

    loader = FakeLoader()
    loader.state = {"cursor": 12345, "shard_id": 7}

    return model, opt, ema, loader


def _fresh_reload_targets():
    """Create a DIFFERENT model/opt/ema — these should be overwritten by the load."""
    torch.manual_seed(999)
    m = ToyModel()
    o = torch.optim.AdamW(m.parameters(), lr=5e-4)
    # Take a different step so state differs from the saver.
    (m(torch.arange(32).reshape(2, 16)).sum() * 3).backward()
    o.step()
    o.zero_grad()
    e = EmaTracker(m, decay=0.9995, device=torch.device("cpu"))
    e.update(m)
    l = FakeLoader()
    l.state = {"cursor": -1, "shard_id": -99}
    return m, o, e, l


def test_parity_ws8_to_ws8():
    model, opt, ema, loader = _populate_and_snapshot()
    logits_pre = _logits(model)
    mhash = _model_hash(model)
    ohash = _optim_hash(opt)
    ehash = _ema_hash(ema)

    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        save_checkpoint(
            out, step=42, model=model, optimizer=opt,
            scheduler_state=42, loader=loader,
            rank=0, world_size=8,
            tokens_consumed=1_234_567, base_seed=429,
            ema_state_dict=ema.state_dict(),
        )

        m2, o2, e2, l2 = _fresh_reload_targets()
        step_o, tok_o, seed_o, ema_sd_o = load_latest_checkpoint(
            out, m2, o2, l2,
            rank=0, world_size=8,
            device=torch.device("cpu"),
            base_seed_fallback=429,
        )
        assert ema_sd_o is not None, "EMA missing from ckpt"
        e2.load_state_dict(ema_sd_o)

        assert step_o == 42
        assert tok_o == 1_234_567
        assert seed_o == 429
        assert torch.equal(logits_pre, _logits(m2)), "logits differ after reload"
        assert _model_hash(m2) == mhash, "model hash mismatch"
        assert _optim_hash(o2) == ohash, "optimizer hash mismatch"
        assert _ema_hash(e2) == ehash, "EMA hash mismatch"
        assert l2.state == loader.state, "loader state mismatch"
    print("  test_parity_ws8_to_ws8 OK")


def test_parity_ws8_to_ws1():
    """Scale-down reload. Verifies non-RNG invariants still round-trip;
    rank 0's RNG is always present in the saved list, so its state loads
    cleanly regardless of saved world_size."""
    model, opt, ema, loader = _populate_and_snapshot()
    logits_pre = _logits(model)
    mhash = _model_hash(model)
    ohash = _optim_hash(opt)
    ehash = _ema_hash(ema)

    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        save_checkpoint(
            out, step=7, model=model, optimizer=opt,
            scheduler_state=7, loader=loader,
            rank=0, world_size=8,  # claims ws=8 even though not actually dist
            tokens_consumed=999, base_seed=42,
            ema_state_dict=ema.state_dict(),
        )

        m2, o2, e2, l2 = _fresh_reload_targets()
        step_o, tok_o, seed_o, ema_sd_o = load_latest_checkpoint(
            out, m2, o2, l2,
            rank=0, world_size=1,       # <-- scale-down
            device=torch.device("cpu"),
            base_seed_fallback=42,
        )
        assert ema_sd_o is not None
        e2.load_state_dict(ema_sd_o)

        assert step_o == 7
        assert tok_o == 999
        assert seed_o == 42
        assert torch.equal(logits_pre, _logits(m2))
        assert _model_hash(m2) == mhash
        assert _optim_hash(o2) == ohash
        assert _ema_hash(e2) == ehash
        assert l2.state == loader.state
    print("  test_parity_ws8_to_ws1 OK")


def test_legacy_ckpt_returns_none_ema():
    """A ckpt missing the 'ema' key (legacy pre-distill-v1) must return
    ema=None, not raise, and not clobber the caller's fresh EMA."""
    model, opt, _ema, loader = _populate_and_snapshot()

    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        save_checkpoint(
            out, step=3, model=model, optimizer=opt,
            scheduler_state=3, loader=loader,
            rank=0, world_size=1,
            tokens_consumed=100, base_seed=1,
            ema_state_dict=None,   # legacy case
        )

        m2, o2, e2, l2 = _fresh_reload_targets()
        step_o, tok_o, seed_o, ema_sd_o = load_latest_checkpoint(
            out, m2, o2, l2,
            rank=0, world_size=1,
            device=torch.device("cpu"),
            base_seed_fallback=1,
        )
        assert ema_sd_o is None, f"expected None, got {type(ema_sd_o)}"
        assert step_o == 3 and tok_o == 100 and seed_o == 1
    print("  test_legacy_ckpt_returns_none_ema OK")


if __name__ == "__main__":
    test_parity_ws8_to_ws8()
    test_parity_ws8_to_ws1()
    test_legacy_ckpt_returns_none_ema()
    print("all pass")
