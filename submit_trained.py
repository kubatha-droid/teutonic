#!/usr/bin/env python3
"""Submit a trained Teutonic-III checkpoint to HF + Bittensor.

Unlike miner.py (which creates a noise-perturbation of the king), this
uploads a specific trained .safetensors file as the challenger. The chain
payload format is preserved from miner.py so the validator decodes it the
same way.

Expected repo name: <hf-user>/Teutonic-III-<suffix>  (regex-matches
^[^/]+/Teutonic-III-.+$ which the validator enforces).

Default mode is DRY-RUN (prints plan, touches no external system). Pass
--go to actually create the repo, upload the weights, and submit the
chain reveal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("submit")


HF_TOKEN = os.environ.get("HF_TOKEN", "")
NETUID = int(os.environ.get("TEUTONIC_NETUID", "3"))
NETWORK = os.environ.get("TEUTONIC_NETWORK", "finney")
WALLET_NAME = os.environ.get("BT_WALLET_NAME", "subnet3")
DASHBOARD_URL = os.environ.get(
    "TEUTONIC_DASHBOARD_URL",
    "https://s3.hippius.com/teutonic-sn3/dashboard.json",
)
SEED_REPO_DEFAULT = "unconst/Teutonic-III"


def fetch_dashboard_king() -> dict | None:
    """Fetch current king info from the dashboard.

    Returns {hf_repo, king_revision, king_hash, reign_number, ...} or None
    if the dashboard is unreachable or malformed. Hippius S3 is flaky; one
    retry is enough to absorb most transient failures.
    """
    import urllib.request, urllib.error
    last_exc: Optional[BaseException] = None
    for attempt in range(2):
        try:
            with urllib.request.urlopen(DASHBOARD_URL, timeout=15) as r:
                data = json.loads(r.read())
            king = data.get("king")
            if king and king.get("hf_repo"):
                return king
            return None
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            last_exc = e
            time.sleep(1)
    log.warning("dashboard fetch failed after retry: %s: %s",
                type(last_exc).__name__, last_exc)
    return None


def sha256_safetensors_dir(path: Path) -> str:
    """SHA256 over sorted *.safetensors files — matches miner.sha256_dir."""
    h = hashlib.sha256()
    for p in sorted(path.glob("*.safetensors")):
        with open(p, "rb") as f:
            while True:
                chunk = f.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
    return h.hexdigest()


def human_gb(n: int) -> str:
    return f"{n / 1e9:.2f} GB"


def main() -> int:
    p = argparse.ArgumentParser(description="Submit a trained Teutonic-III checkpoint")
    p.add_argument("--submission-path", required=True,
                   help="Path to trained .safetensors file")
    p.add_argument("--hotkey", required=True,
                   help="Hotkey name (e.g. 'subnet3@1' — matches dir in "
                        "~/.bittensor/wallets/<coldkey>/hotkeys/)")
    p.add_argument("--hf-user", required=True,
                   help="HuggingFace username (repo owner)")
    p.add_argument("--suffix", required=True,
                   help="Repo suffix; final repo = <hf-user>/Teutonic-III-<suffix>")
    p.add_argument("--seed-repo", default=None,
                   help="Override king repo. Default: auto-detected from "
                        "dashboard (current chain king). Fallback: "
                        f"{SEED_REPO_DEFAULT} if dashboard unreachable.")
    p.add_argument("--seed-revision", default=None,
                   help="Pin seed repo to a specific revision SHA. Default: "
                        "auto-detected from dashboard's current king.")
    p.add_argument("--skip-dashboard", action="store_true",
                   help="Don't query dashboard; use --seed-repo literally "
                        "(or the hard-coded default). Useful for offline tests.")
    p.add_argument("--blocks-until-reveal", type=int, default=3,
                   help="Matches miner.py default")
    p.add_argument("--king-snapshot-dir", default="/tmp/teutonic/submit/king",
                   help="Where to place the king snapshot (for king_hash)")
    p.add_argument("--stage-dir", default="/tmp/teutonic/submit/stage",
                   help="Where to stage the challenger repo for upload")
    p.add_argument("--go", action="store_true",
                   help="Actually execute. Without --go, this is a dry run.")
    args = p.parse_args()

    dry = not args.go

    # ---- preflight sanity -----------------------------------------------
    if not HF_TOKEN:
        log.error("HF_TOKEN is not set in the environment")
        return 1

    sub_path = Path(args.submission_path)
    if not sub_path.exists():
        log.error(f"submission file missing: {sub_path}")
        return 1

    # Resolve king: dashboard overrides the --seed-repo default so we always
    # target the actual current chain king. If user passed --seed-repo
    # explicitly, respect it (they know what they're doing). If --skip-
    # dashboard, fall back to the legacy default.
    dashboard_king: Optional[dict] = None
    if not args.skip_dashboard and args.seed_repo is None:
        dashboard_king = fetch_dashboard_king()
        if dashboard_king:
            args.seed_repo = dashboard_king["hf_repo"]
            if args.seed_revision is None:
                args.seed_revision = dashboard_king.get("king_revision")
            log.info("dashboard: current king = %s@%s (reign #%s, "
                     "crowned %s, king_hash=%s)",
                     args.seed_repo,
                     (args.seed_revision or "HEAD")[:12],
                     dashboard_king.get("reign_number"),
                     dashboard_king.get("crowned_at", "?"),
                     (dashboard_king.get("king_hash") or "?")[:16])
    if args.seed_repo is None:
        args.seed_repo = SEED_REPO_DEFAULT
        log.warning("falling back to seed repo default %s (dashboard not "
                    "consulted or returned no king)", SEED_REPO_DEFAULT)

    challenger_repo = f"{args.hf_user}/Teutonic-III-{args.suffix}"

    log.info("=" * 66)
    log.info("%-20s %s", "MODE", "DRY RUN" if dry else "LIVE — WILL PUSH")
    log.info("=" * 66)
    log.info("%-20s %s (%s)", "submission_path", sub_path,
             human_gb(sub_path.stat().st_size))
    log.info("%-20s %s", "hotkey", args.hotkey)
    log.info("%-20s %s", "wallet (coldkey)", WALLET_NAME)
    log.info("%-20s %s", "target HF repo", challenger_repo)
    log.info("%-20s %s", "seed_repo", args.seed_repo)
    log.info("%-20s %s", "seed_revision", args.seed_revision or "HEAD")
    log.info("%-20s %d", "netuid", NETUID)
    log.info("%-20s %s", "network", NETWORK)
    log.info("%-20s %d", "blocks_until_reveal", args.blocks_until_reveal)
    log.info("=" * 66)

    # ---- imports (deferred so --help is fast even if bittensor isn't set up)
    import bittensor as bt
    from huggingface_hub import HfApi, snapshot_download
    # bittensor resets the root logger to WARNING on import. Put it back so
    # our log.info() output is visible through the rest of the run.
    logging.getLogger().setLevel(logging.INFO)
    log.setLevel(logging.INFO)

    api = HfApi(token=HF_TOKEN)
    who = api.whoami(token=HF_TOKEN)
    whoami_name = who.get("name", "?")
    log.info("HF whoami: %s (type=%s, email=%s)",
             whoami_name, who.get("type"), who.get("email", "?"))
    if whoami_name != args.hf_user:
        log.warning(
            "whoami name (%s) != requested hf_user (%s) — upload will only "
            "succeed if %s is an org you have write access to",
            whoami_name, args.hf_user, args.hf_user,
        )

    # bittensor 10.x renamed bt.wallet -> bt.Wallet, bt.subtensor -> bt.Subtensor.
    Wallet = getattr(bt, "Wallet", None) or getattr(bt, "wallet")
    wallet = Wallet(name=WALLET_NAME, hotkey=args.hotkey)
    log.info("wallet coldkey: %s", wallet.coldkeypub.ss58_address)
    log.info("wallet hotkey : %s", wallet.hotkey.ss58_address)

    # ---- stage 1: download king snapshot, compute king_hash -------------
    king_dir = Path(args.king_snapshot_dir)
    if king_dir.exists():
        shutil.rmtree(king_dir)
    king_dir.mkdir(parents=True)

    log.info("downloading seed (king) from %s@%s -> %s",
             args.seed_repo, (args.seed_revision or "HEAD")[:12], king_dir)
    snapshot_download(
        args.seed_repo,
        local_dir=str(king_dir),
        token=HF_TOKEN,
        revision=args.seed_revision,
        allow_patterns=[
            "*.safetensors",
            "config.json",
            "tokenizer*",
            "special_tokens*",
            "generation_config.json",
        ],
    )
    king_files = sorted(king_dir.glob("*.safetensors"))
    log.info("king safetensors count: %d", len(king_files))
    for f in king_files:
        log.info("  %s (%s)", f.name, human_gb(f.stat().st_size))
    king_hash = sha256_safetensors_dir(king_dir)
    log.info("king SHA256 (full):   %s", king_hash)
    log.info("king SHA256 (prefix): %s", king_hash[:16])

    # If dashboard gave us a king_hash, verify ours matches. A mismatch means
    # the dashboard view and what we actually fetched from HF have diverged —
    # most likely the repo was updated between dashboard read and our fetch,
    # or the dashboard is stale. Either way, submitting against a hash the
    # validator doesn't recognize will get rejected.
    if dashboard_king and dashboard_king.get("king_hash"):
        if king_hash != dashboard_king["king_hash"]:
            log.error("king hash MISMATCH: computed %s vs dashboard %s",
                      king_hash[:16], dashboard_king["king_hash"][:16])
            log.error("king repo may have moved; aborting to avoid a "
                      "chain submission against a stale king reference")
            return 1
        log.info("king hash matches dashboard: %s", king_hash[:16])

    # ---- stage 2: build challenger staging dir --------------------------
    stage = Path(args.stage_dir)
    if stage.exists():
        shutil.rmtree(stage)
    shutil.copytree(king_dir, stage)
    # Remove ALL king safetensors (single or sharded) then drop in ours.
    for f in sorted(stage.glob("*.safetensors")):
        f.unlink()
    dst = stage / "model.safetensors"
    log.info("copying trained weights %s -> %s", sub_path, dst)
    shutil.copyfile(sub_path, dst)

    # Sanity: confirm all expected aux files survive in stage.
    for required in ("config.json",):
        if not (stage / required).exists():
            log.error(f"staging is missing required file: {required}")
            return 1

    # Normalize tied-embedding layout. HF's save_pretrained omits lm_head.weight
    # when config.tie_word_embeddings is true (it's aliased to embed_tokens),
    # so king's safetensors has 311 tensors. Strip the duplicate here to match
    # king's layout.
    #
    # NOTE: checkpoint.py::save_submission_checkpoint now strips lm_head.weight
    # at save time (Task 1, April 22). For any submission produced after that,
    # this block is a no-op — `dropped` is empty, `if dropped:` short-circuits,
    # no rewrite happens. Retained defensively for:
    #   (a) submissions saved BEFORE the save-side strip landed (still on disk
    #       and still valid for chain submission);
    #   (b) external safetensors files passed via --submission-path that
    #       weren't produced by our save_submission_checkpoint.
    # Can be removed in a future cleanup once no pre-strip submissions remain.
    with open(stage / "config.json") as f:
        stage_cfg = json.load(f)
    if stage_cfg.get("tie_word_embeddings"):
        from safetensors.torch import load_file as _load, save_file as _save
        sd = _load(str(dst), device="cpu")
        dropped = [k for k in ("lm_head.weight",) if k in sd]
        if dropped:
            for k in dropped:
                del sd[k]
            tmp = dst.with_suffix(".safetensors.tmp")
            _save(sd, str(tmp))
            os.replace(tmp, dst)
            log.info("tied embeddings: dropped %s from challenger "
                     "(matches king layout). New size: %s",
                     ", ".join(dropped), human_gb(dst.stat().st_size))

    challenger_hash = sha256_safetensors_dir(stage)
    log.info("challenger SHA256: %s", challenger_hash)

    payload = f"{king_hash[:16]}:{challenger_repo}:{challenger_hash}"
    log.info("chain payload (%d chars): %s", len(payload), payload)

    # Show what would be uploaded.
    log.info("staging contents:")
    total = 0
    for p in sorted(stage.iterdir()):
        if p.is_file():
            sz = p.stat().st_size
            total += sz
            log.info("  %-40s %s", p.name, human_gb(sz))
    log.info("staging total: %s", human_gb(total))

    if dry:
        log.info("DRY RUN — would now:")
        log.info("  1. api.create_repo('%s', exist_ok=True, private=False)", challenger_repo)
        log.info("  2. api.upload_folder(folder='%s', repo='%s',", stage, challenger_repo)
        log.info("       allow_patterns=['*.safetensors','config.json','tokenizer*','special_tokens*'])")
        log.info("  3. subtensor.set_reveal_commitment(wallet, netuid=%d,", NETUID)
        log.info("       data='%s', blocks_until_reveal=%d)", payload, args.blocks_until_reveal)
        log.info("staging preserved at %s for inspection", stage)
        log.info("run again with --go to actually submit")
        return 0

    # ---- LIVE path ------------------------------------------------------
    log.info("creating HF repo: %s", challenger_repo)
    api.create_repo(challenger_repo, exist_ok=True, private=False, token=HF_TOKEN)

    log.info("uploading staging -> %s (this takes minutes for ~7.8 GB)", challenger_repo)
    t0 = time.time()
    api.upload_folder(
        folder_path=str(stage),
        repo_id=challenger_repo,
        commit_message=(f"Trained submission from {args.hotkey} "
                        f"(file={sub_path.name}, sha={challenger_hash[:16]})"),
        allow_patterns=["*.safetensors", "config.json", "tokenizer*",
                        "special_tokens*", "generation_config.json"],
        token=HF_TOKEN,
    )
    log.info("upload complete in %.1fs: https://huggingface.co/%s",
             time.time() - t0, challenger_repo)

    Subtensor = getattr(bt, "Subtensor", None) or getattr(bt, "subtensor")
    subtensor = Subtensor(network=NETWORK)
    log.info("submitting reveal commitment...")
    success, block = subtensor.set_reveal_commitment(
        wallet=wallet,
        netuid=NETUID,
        data=payload,
        blocks_until_reveal=args.blocks_until_reveal,
    )
    if success:
        log.info("reveal committed at block %s", block)
        log.info("validator will see it once revealed (~30 s)")
        # Auto-pin the submission so rolling cleanup can't evict the exact
        # weights the validator will evaluate. Filename convention:
        # submissions/step_NNNNNNN.safetensors -> out_dir is sub_path.parent.parent.
        try:
            from checkpoint import pin_submission
            stem = sub_path.stem  # step_NNNNNNN
            if stem.startswith("step_"):
                step_n = int(stem[len("step_"):])
                out_dir = sub_path.parent.parent
                marker = pin_submission(out_dir, step_n,
                                        reason=f"chain_submitted:{args.hotkey}")
                log.info("pinned submission step %d (%s)", step_n, marker)
            else:
                log.warning("submission filename %s does not match step_NNNNNNN; "
                            "skipping auto-pin", sub_path.name)
        except Exception as e:
            log.warning("auto-pin failed (non-fatal): %s: %s",
                        type(e).__name__, e)
        return 0
    log.error("reveal commitment FAILED — HF upload is live but chain tx failed")
    return 1


if __name__ == "__main__":
    sys.exit(main())
