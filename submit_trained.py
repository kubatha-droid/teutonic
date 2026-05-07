#!/usr/bin/env python3
"""Submit a trained Teutonic-VIII checkpoint to HF + Bittensor.

Unlike miner.py (which creates a noise-perturbation of the king), this
uploads a specific trained .safetensors file as the challenger. The chain
payload format is preserved from miner.py so the validator decodes it the
same way.

Expected repo name: <hf-user>/Teutonic-VIII-<coldkey-prefix>-<suffix>  (regex-matches
^[^/]+/Teutonic-VIII-.+$ which the validator enforces, plus coldkey prefix gate per a36e71d).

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
SEED_REPO_DEFAULT = "unconst/Teutonic-XXIV"
REPO_PREFIX_DEFAULT = os.environ.get("TEUTONIC_REPO_PREFIX", "Teutonic-XXIV")


# Strict whitelist of filenames permitted for HF upload. Anything not on
# this list (training_state, optimizer.pt, loss logs, trainer_args, any
# distill_v1 artifact, abort dumps, etc.) is excluded with a loud warning
# regardless of how it ended up in the staging dir. Patterns are matched
# with fnmatch so `model-*.safetensors` covers sharded saves.
ALLOWED_UPLOAD_PATTERNS: tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "model-*.safetensors",
    "model.safetensors.index.json",
    "tokenizer.model",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "README.md",
)

# The only model-card content we publish. Overrides whatever README.md the
# king snapshot or the user's working tree dropped into staging, so nothing
# from training-time notes or loss logs can leak via the model card.
MINIMAL_README = """---
license: apache-2.0
library_name: transformers
---
"""


# HF transformers AutoConfig auto-injects metadata that would expose operator
# paths, king revisions, and stack choices on submission upload. Strip during
# normalize_staged_tie_embedding's config.json read/write pass.
LEAKY_CONFIG_KEYS: tuple[str, ...] = (
    "_name_or_path",
    "_commit_hash",
    "_attn_implementation_internal",
    "transformers_version",
    "auto_map",
    "_diffusers_version",
    "_pipeline_tag",
)


def _is_whitelisted(name: str) -> bool:
    import fnmatch
    return any(fnmatch.fnmatchcase(name, pat) for pat in ALLOWED_UPLOAD_PATTERNS)


def filter_staging_for_upload(stage: Path) -> tuple[list[str], list[str]]:
    """Return (allowed, rejected) filenames in `stage`. Logs a WARNING for
    each rejected file. Directory entries are always rejected (we never
    upload subdirectories)."""
    allowed: list[str] = []
    rejected: list[str] = []
    for p in sorted(stage.iterdir()):
        if not p.is_file():
            rejected.append(p.name + "/")
            log.warning("upload excluded (not a regular file): %s", p.name)
            continue
        if _is_whitelisted(p.name):
            allowed.append(p.name)
        else:
            rejected.append(p.name)
            log.warning("upload excluded (not in whitelist): %s (%s)",
                        p.name, human_gb(p.stat().st_size))
    return allowed, rejected


def write_minimal_readme(stage: Path) -> None:
    """Write the minimal README.md to the staging dir, overwriting any
    existing README.md. Called immediately before upload so nothing from
    training-time notes leaks via the model card."""
    readme = stage / "README.md"
    prev_existed = readme.exists()
    readme.write_text(MINIMAL_README)
    if prev_existed:
        log.info("README.md: overwrote existing with minimal card")
    else:
        log.info("README.md: wrote minimal card")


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


def normalize_staged_tie_embedding(stage: Path) -> dict:
    """Force tie_word_embeddings=True in staged config.json and strip
    lm_head.weight from the challenger safetensors if present. Some historical
    kings (iris-999) ship tie=false; copying that config through ships a
    challenger that the validator loads with a random lm_head = ~12 nats.

    Returns a small summary dict (source_tie, dropped_keys, new_size_bytes).
    Raises on any inconsistency that would silently corrupt the submission.
    """
    from safetensors.torch import load_file as _load, save_file as _save

    cfg_path = stage / "config.json"
    with open(cfg_path) as f:
        cfg = json.load(f)
    source_tie = bool(cfg.get("tie_word_embeddings", False))
    cfg["tie_word_embeddings"] = True
    # Strip leaky metadata: HF transformers auto-injects these on load,
    # exposing operator paths (_name_or_path), king revision (_commit_hash),
    # stack choice (_attn_implementation_internal), and library version.
    dropped_cfg_keys = [k for k in LEAKY_CONFIG_KEYS if k in cfg]
    for k in dropped_cfg_keys:
        del cfg[k]
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)

    model_files = sorted(stage.glob("*.safetensors"))
    if not model_files:
        raise AssertionError(f"no *.safetensors in staging dir {stage}")
    # Multi-shard accepted (Quasar XXIV is 52GB, must shard). iris-999 shipped
    # 6 shards and was accepted by validator.
    log.info("staged %d safetensors shard(s)", len(model_files))

    # Locate which shard contains embed_tokens / lm_head (may be different shards).
    from safetensors import safe_open as _safe_open
    embed_shard = None
    lm_head_shard = None
    embed_shape = None
    lm_head_shape = None
    for sf in model_files:
        with _safe_open(str(sf), framework="pt") as f:
            for k in f.keys():
                if k == "model.embed_tokens.weight":
                    embed_shard = sf
                    embed_shape = tuple(f.get_slice(k).get_shape())
                elif k == "lm_head.weight":
                    lm_head_shard = sf
                    lm_head_shape = tuple(f.get_slice(k).get_shape())

    if embed_shape is None:
        raise AssertionError(
            "model.embed_tokens.weight missing from challenger — "
            "re-tie on download would fail"
        )

    dropped: list[str] = []
    new_size = sum(sf.stat().st_size for sf in model_files)
    if lm_head_shape is not None:
        if lm_head_shape != embed_shape:
            raise AssertionError(
                f"lm_head.weight {lm_head_shape} vs embed_tokens.weight {embed_shape} "
                f"shapes differ — tied layout would re-tie to wrong weights"
            )
        # Strip lm_head.weight from whichever shard contains it. Also patch the index.
        sd = _load(str(lm_head_shard), device="cpu")
        del sd["lm_head.weight"]
        tmp = lm_head_shard.with_suffix(".safetensors.tmp")
        _save(sd, str(tmp))
        os.replace(tmp, lm_head_shard)
        dropped.append(f"lm_head.weight (from {lm_head_shard.name})")

        # Update the index file if present
        index_path = stage / "model.safetensors.index.json"
        if index_path.exists():
            with open(index_path) as f:
                idx = json.load(f)
            wm = idx.get("weight_map", {})
            if "lm_head.weight" in wm:
                del wm["lm_head.weight"]
                idx["weight_map"] = wm
                if "metadata" in idx:
                    idx["metadata"]["total_size"] = sum(
                        sf.stat().st_size for sf in stage.glob("*.safetensors")
                    )
                with open(index_path, "w") as f:
                    json.dump(idx, f, indent=2)

        new_size = sum(sf.stat().st_size for sf in stage.glob("*.safetensors"))

    if source_tie:
        log.info("tied embeddings: staged config already tie=True; "
                 "dropped=%s, new size=%s", dropped, human_gb(new_size))
    else:
        log.warning("tied embeddings: source config had tie=False — FORCED to "
                    "True in staged config; dropped=%s, new size=%s",
                    dropped, human_gb(new_size))
    return {"source_tie": source_tie, "dropped": dropped, "new_size_bytes": new_size,
            "dropped_config_keys": dropped_cfg_keys}


def assert_upload_safe(stage: Path) -> None:
    """Hard-refuse upload unless the staged repo is internally consistent
    with EITHER:
      (A) tie=True + lm_head.weight ABSENT  (re-tied on validator load), or
      (B) tie=False + lm_head.weight PRESENT, shape matches embed_tokens.

    Both layouts are valid; the materializer chooses based on whether the
    king's stored lm_head equals embed_tokens bit-for-bit.
    """
    from safetensors import safe_open

    cfg_path = stage / "config.json"
    if not cfg_path.exists():
        raise AssertionError(f"staged config.json missing: {cfg_path}")
    with open(cfg_path) as f:
        cfg = json.load(f)
    cfg_tie = cfg.get("tie_word_embeddings")
    if cfg_tie not in (True, False):
        raise AssertionError(
            f"staged config tie_word_embeddings={cfg_tie!r} — must be bool"
        )

    model_files = sorted(stage.glob("*.safetensors"))
    if not model_files:
        raise AssertionError("no *.safetensors in staging dir")
    embed_shape: Optional[tuple[int, ...]] = None
    lm_head_shape: Optional[tuple[int, ...]] = None
    for sf in model_files:
        with safe_open(str(sf), framework="pt") as f:
            meta = f.metadata() or {}
            if meta:
                raise AssertionError(
                    f"safetensors {sf.name} has non-empty header metadata "
                    f"{meta!r} - refusing upload (potential training-intel leak)"
                )
            for k in f.keys():
                if k == "model.embed_tokens.weight":
                    embed_shape = tuple(f.get_slice(k).get_shape())
                elif k == "lm_head.weight":
                    lm_head_shape = tuple(f.get_slice(k).get_shape())
    if embed_shape is None:
        raise AssertionError(
            "model.embed_tokens.weight absent from state_dict — "
            "validator load would fail."
        )

    # Verified 2026-05-03: HF loader does NOT actually tie lm_head and embed
    # at Parameter level even with config.tie_word_embeddings=True (different
    # ids, different data_ptrs, bit-different values). The "tie" flag is a
    # config-string-equality requirement enforced by the validator, NOT a
    # load-time behavior. Therefore: lm_head must always be PRESENT (else
    # validator gets random init → catastrophic NLL). The cfg.tie value just
    # needs to MATCH the king's cfg.tie (validator's config_rejected check).
    if lm_head_shape is None:
        raise AssertionError(
            "lm_head.weight absent from state_dict — validator load would "
            "leave it randomly-initialized (~12-15 nat NLL). HF's tie_weights "
            "behavior does NOT actually tie at param level despite config flag."
        )
    if lm_head_shape != embed_shape:
        raise AssertionError(
            f"lm_head.weight {lm_head_shape} vs embed_tokens.weight "
            f"{embed_shape} shape mismatch — refusing upload."
        )
    log.info("upload safety: tie=%s (king's flag preserved), lm_head present "
             "%s, embed_tokens %s — PASS",
             cfg_tie, lm_head_shape, embed_shape)


def derive_coldkey_prefix(wallet_name: str, prefix_len: int = 8) -> str:
    """Read the bittensor wallet's coldkey ss58 and return its first
    `prefix_len` chars. Validator default is 8 (env-tunable via
    TEUTONIC_COLDKEY_PREFIX_LEN); we lock to 8 for stability."""
    import bittensor as bt
    w = bt.Wallet(name=wallet_name)
    ss58 = w.coldkeypub.ss58_address
    if len(ss58) < prefix_len:
        raise RuntimeError(
            f"coldkey ss58 {ss58!r} shorter than required prefix length {prefix_len}"
        )
    return ss58[:prefix_len]


def main() -> int:
    p = argparse.ArgumentParser(description="Submit a trained Teutonic checkpoint to SN3")
    p.add_argument("--submission-path", required=True,
                   help="Path to trained safetensors directory or single file")
    p.add_argument("--hotkey", required=True,
                   help="Hotkey name (e.g. 'subnet3@1' — matches dir in "
                        "~/.bittensor/wallets/<coldkey>/hotkeys/)")
    p.add_argument("--hf-user", required=True,
                   help="HuggingFace username (repo owner)")
    p.add_argument("--suffix", required=True,
                   help="Repo suffix; final repo = <hf-user>/<repo-prefix>-<coldkey-prefix>-<suffix>")
    p.add_argument("--repo-prefix", default=REPO_PREFIX_DEFAULT,
                   help=f"Repo name prefix (default: {REPO_PREFIX_DEFAULT}); "
                        f"override for non-XXIV reigns")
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
    p.add_argument("--wallet-name", default=WALLET_NAME,
                   help=f"Bittensor wallet name (default: {WALLET_NAME}). Used "
                        "for chain submit AND for auto-deriving --coldkey-prefix "
                        "if not supplied.")
    p.add_argument("--coldkey-prefix", default=None,
                   help="First 8 chars of miner coldkey ss58 (case-insensitive "
                        "substring required in HF repo name per validator gate "
                        "a36e71d). Auto-derived from --wallet-name if not supplied.")
    args = p.parse_args()

    # Auto-derive coldkey prefix from wallet if not supplied. Reads coldkey
    # ss58 via bittensor SDK and takes the first 8 chars (validator default
    # per TEUTONIC_COLDKEY_PREFIX_LEN env var; we lock to 8 for stability).
    if args.coldkey_prefix is None:
        args.coldkey_prefix = derive_coldkey_prefix(args.wallet_name)
        log.info("auto-derived coldkey prefix: %s (from wallet=%s)",
                 args.coldkey_prefix, args.wallet_name)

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

    # Repo name embeds the coldkey prefix in the basename to satisfy the
    # validator's coldkey-required gate (a36e71d, 2026-04-28). Pattern:
    #   {hf_user}/{repo_prefix}-{coldkey_prefix}-{suffix}
    # repo_prefix defaults to Teutonic-XXIV (current king); set --repo-prefix
    # or TEUTONIC_REPO_PREFIX env var to override (e.g. Teutonic-VIII).
    repo_prefix = getattr(args, "repo_prefix", None) or REPO_PREFIX_DEFAULT
    challenger_repo = f"{args.hf_user}/{repo_prefix}-{args.coldkey_prefix}-{args.suffix}"
    import re as _re
    _REPO_PATTERN = _re.compile(rf"^[^/]+/{_re.escape(repo_prefix)}-.+$")
    if not _REPO_PATTERN.match(challenger_repo):
        raise RuntimeError(
            f"repo name {challenger_repo!r} doesn't match REPO_PATTERN "
            f"^[^/]+/{repo_prefix}-.+$"
        )
    if args.coldkey_prefix.lower() not in challenger_repo.lower():
        raise RuntimeError(
            f"repo name {challenger_repo!r} missing coldkey prefix "
            f"{args.coldkey_prefix!r} (validator a36e71d requires substring presence)"
        )
    if len(challenger_repo) > 96:
        raise RuntimeError(
            f"repo name {challenger_repo!r} exceeds HF 96-char limit "
            f"({len(challenger_repo)} chars)"
        )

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

    if sub_path.is_dir():
        # Multi-shard materialized dir from materialize_submit_ready.py:
        # copytree the whole directory directly. Trust its layout (config,
        # tokenizer, all safetensor shards, index.json) — the materializer
        # is responsible for getting tie_word_embeddings + lm_head right
        # for the king it stacked on.
        log.info("copying materialized dir %s -> %s (multi-shard mode)",
                 sub_path, stage)
        shutil.copytree(sub_path, stage)
    else:
        # Legacy: single .safetensors file. Copy king's aux files, then drop
        # the single submission file in.
        shutil.copytree(king_dir, stage)
        for f in sorted(stage.glob("*.safetensors")):
            f.unlink()
        dst = stage / "model.safetensors"
        log.info("copying trained weights %s -> %s (single-file mode)",
                 sub_path, dst)
        shutil.copyfile(sub_path, dst)

    # Sanity: confirm all expected aux files survive in stage.
    for required in ("config.json",):
        if not (stage / required).exists():
            log.error(f"staging is missing required file: {required}")
            return 1

    # tie_word_embeddings normalization: ONLY apply for legacy single-file
    # submissions. Multi-shard materialized dirs already encode the correct
    # tie state for the king they stacked on (the materializer detects
    # untied lm_head bit-by-bit and sets cfg.tie=False accordingly —
    # see feedback_xxiv_lm_head_untied.md, 2026-05-03).
    if sub_path.is_dir():
        log.info("multi-shard input: skipping normalize_staged_tie_embedding "
                 "(materializer is authoritative)")
        # Belt-and-suspenders leak-strip in case king's config.json had
        # any of the HF auto-injected keys.
        cfg_path = stage / "config.json"
        with open(cfg_path) as f:
            cfg = json.load(f)
        dropped = [k for k in LEAKY_CONFIG_KEYS if k in cfg]
        if dropped:
            for k in dropped:
                del cfg[k]
            with open(cfg_path, "w") as f:
                json.dump(cfg, f, indent=2)
            log.info("multi-shard: stripped leaky config keys: %s", dropped)
    else:
        normalize_staged_tie_embedding(stage)

    challenger_hash = sha256_safetensors_dir(stage)
    log.info("challenger SHA256: %s", challenger_hash)

    payload = f"{king_hash[:16]}:{challenger_repo}:{challenger_hash}"
    log.info("chain payload (%d chars): %s", len(payload), payload)

    # Write the minimal model card, overriding anything in staging.
    # Do this BEFORE the whitelist filter so README.md is in the allowed set.
    write_minimal_readme(stage)

    # Apply the strict whitelist. Rejected files get a WARNING line each —
    # anything that was in staging but won't be uploaded is flagged loudly.
    allowed, rejected = filter_staging_for_upload(stage)

    # Hard gate: config + state_dict must be consistent with tied layout.
    # Any inconsistency raises; never let a broken submission reach the chain.
    assert_upload_safe(stage)

    log.info("upload plan (whitelisted, %d file%s):",
             len(allowed), "" if len(allowed) == 1 else "s")
    total = 0
    for name in allowed:
        sz = (stage / name).stat().st_size
        total += sz
        log.info("  %-40s %s", name, human_gb(sz))
    log.info("upload total: %s", human_gb(total))
    if rejected:
        log.warning("%d file%s excluded from upload (see warnings above): %s",
                    len(rejected), "" if len(rejected) == 1 else "s",
                    ", ".join(rejected))

    if dry:
        log.info("DRY RUN — would now:")
        log.info("  1. api.create_repo('%s', exist_ok=True, private=False)", challenger_repo)
        log.info("  2. api.upload_folder(folder='%s', repo='%s',", stage, challenger_repo)
        log.info("       allow_patterns=%s)", list(ALLOWED_UPLOAD_PATTERNS))
        log.info("  3. subtensor.set_reveal_commitment(wallet, netuid=%d,", NETUID)
        log.info("       data='%s', blocks_until_reveal=%d)", payload, args.blocks_until_reveal)
        log.info("staging preserved at %s for inspection", stage)
        log.info("run again with --go to actually submit")
        return 0

    # ---- LIVE path ------------------------------------------------------
    log.info("creating HF repo: %s", challenger_repo)
    api.create_repo(challenger_repo, exist_ok=True, private=False, token=HF_TOKEN)

    # TODO(sanitization): generation_config.json is currently uploaded as-is.
    # Standard fields (bos_token_id, eos_token_id, transformers_version,
    # _from_model_config) are bounded and low-risk. Audit whenever king's
    # generation_config gains custom fields (sampling defaults, repetition
    # penalties, etc.) that could hint at our use case.
    log.info("uploading staging -> %s (this takes minutes for ~7.8 GB)", challenger_repo)
    t0 = time.time()
    # Commit message intentionally opaque: don't leak hotkey alias, internal
    # snapshot dir name (which often hints at training milestone like
    # "_t60m"), or any recipe-revealing text into the HF git log.
    api.upload_folder(
        folder_path=str(stage),
        repo_id=challenger_repo,
        commit_message=f"upload {challenger_hash[:8]}",
        # Strict whitelist — matches the filter_staging_for_upload patterns.
        # Server-side glob filter is a belt-and-suspenders layer against any
        # file added to staging between our local filter call and the upload.
        allow_patterns=list(ALLOWED_UPLOAD_PATTERNS),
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
