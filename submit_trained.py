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
import logging
import os
import shutil
import sys
import time
from pathlib import Path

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
    p.add_argument("--seed-repo", default="unconst/Teutonic-III",
                   help="King/seed repo — used as the source of aux files "
                        "and the king_hash in the chain payload")
    p.add_argument("--seed-revision", default=None,
                   help="Pin seed repo to a specific revision SHA")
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
