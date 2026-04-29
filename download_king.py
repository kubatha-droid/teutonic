#!/usr/bin/env python3
"""
Download the Teutonic king model to a local path, pinned to a specific revision.

Why pin:
  * The validator always re-pulls the king by revision, so our local eval must
    compare against the exact commit that's currently king on-chain.  If we
    let HF resolve "main", a new push could silently change what we're
    comparing against mid-run.
  * Reproducibility: a resume days later loads the same weights.

Usage:
    python download_king.py \
        --repo CargoHull/Teutonic-I-bin \
        --revision a8ef2dc24c40e3ba41b7d1040af08e6f528e5d15 \
        --dest ~/teutonic/king_snapshot

If --revision is omitted we pin to whatever "main" resolves to right now
and record it to a pinned_revision.txt so re-runs use the same one.
"""
import argparse
import sys
from pathlib import Path
from huggingface_hub import snapshot_download, HfApi


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="CargoHull/Teutonic-I-bin")
    p.add_argument("--revision", default=None,
                   help="Git commit SHA. If omitted, resolves and pins main.")
    p.add_argument("--dest", required=True, help="Local directory to download into")
    args = p.parse_args()

    dest = Path(args.dest).expanduser()
    dest.mkdir(parents=True, exist_ok=True)

    pinned_file = dest / "pinned_revision.txt"

    revision = args.revision
    if revision is None:
        # If we've already pinned from a previous run, reuse that.
        if pinned_file.exists():
            revision = pinned_file.read_text().strip()
            print(f"reusing previously pinned revision: {revision}")
        else:
            api = HfApi()
            info = api.model_info(args.repo)
            revision = info.sha
            print(f"resolved main -> {revision}")

    print(f"downloading {args.repo} @ {revision} to {dest}")
    snapshot_download(
        repo_id=args.repo,
        revision=revision,
        local_dir=str(dest),
        local_dir_use_symlinks=False,  # real files, not symlinks into cache
        allow_patterns=[
            "config.json",
            "*.safetensors",
            "tokenizer*",
            "special_tokens_map.json",
            "generation_config.json",
        ],
    )
    pinned_file.write_text(revision + "\n")
    print(f"done. pinned revision recorded in {pinned_file}")

    # Quick sanity check
    cfg = dest / "config.json"
    sft = list(dest.glob("*.safetensors"))
    if not cfg.exists() or not sft:
        print("WARNING: expected files missing", file=sys.stderr)
        sys.exit(1)
    total_gb = sum(f.stat().st_size for f in sft) / 1e9
    print(f"OK: config.json + {len(sft)} safetensors file(s), {total_gb:.2f} GB total")


if __name__ == "__main__":
    main()
