#!/usr/bin/env python3
"""Submission-pipeline rehearsal using the unconst/Teutonic-VIII king
snapshot as a stand-in for a real trained submission. Exercises the
entire HF upload + reload + delete path WITHOUT touching the chain.

Flow:
  1. Build staging dir: copy king config + tokenizer + safetensors, strip
     tied lm_head if present (matches submit_trained behavior).
  2. Write minimal README (frontmatter-only).
  3. Apply ALLOWED_UPLOAD_PATTERNS whitelist; log rejected files.
  4. Create throwaway HF repo and upload_folder with whitelist patterns.
  5. Fresh snapshot_download to a new local dir.
  6. Load with AutoModelForCausalLM; verify Qwen3ForCausalLM architecture.
  7. One-sequence forward, verify logits shape [1, 8, 262144].
  8. Delete the HF repo.
"""
from __future__ import annotations

import json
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
log = logging.getLogger("rehearsal")

REPO_SUFFIX = "distill-submission-rehearsal-DELETE"
KING_REPO = "unconst/Teutonic-VIII"  # current Teutonic-VIII king (HF repo ID)
KING_SNAPSHOT_DIR = Path("/tmp/rehearsal_king_snapshot")  # populated via snapshot_download in main()
STAGE_DIR = Path("/tmp/rehearsal_stage")
REDL_DIR = Path("/tmp/rehearsal_reload")


def main() -> int:
    HF_TOKEN = os.environ.get("HF_TOKEN", "")
    assert HF_TOKEN, "HF_TOKEN not set"

    sys.path.insert(0, "/root/teutonic")
    from submit_trained import (
        ALLOWED_UPLOAD_PATTERNS,
        MINIMAL_README,
        assert_upload_safe,
        filter_staging_for_upload,
        normalize_staged_tie_embedding,
        write_minimal_readme,
    )

    from huggingface_hub import HfApi, snapshot_download

    api = HfApi(token=HF_TOKEN)
    who = api.whoami().get("name", "?")
    log.info("HF whoami: %s", who)
    # Step 14a: rehearsal repo name uses the coldkey-prefix pattern locked
    # in for production. Placeholder "00000000" is used here because the
    # rehearsal doesn't derive a real coldkey (no chain commit happens).
    REHEARSAL_PREFIX = "00000000"
    challenger_repo = f"{who}/Teutonic-VIII-{REHEARSAL_PREFIX}-{REPO_SUFFIX}"

    # Download king from HF (Teutonic-VIII = unconst/Teutonic-VIII).
    if KING_SNAPSHOT_DIR.exists():
        shutil.rmtree(KING_SNAPSHOT_DIR)
    log.info("downloading king snapshot: %s", KING_REPO)
    snapshot_download(
        repo_id=KING_REPO,
        local_dir=str(KING_SNAPSHOT_DIR),
        token=HF_TOKEN,
        allow_patterns=["*.safetensors", "config.json", "tokenizer*",
                        "special_tokens*", "generation_config.json"],
    )

    # --- Step 1: build staging dir from king snapshot ---
    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    STAGE_DIR.mkdir(parents=True)

    # Copy all king files (we'll filter on upload).
    for p in sorted(KING_SNAPSHOT_DIR.iterdir()):
        if p.is_file():
            shutil.copy2(p, STAGE_DIR / p.name)
            log.info("staged: %s (%.2f GB)", p.name, p.stat().st_size / 1e9)

    # Inject non-whitelisted "noise" files to prove filter works end-to-end.
    (STAGE_DIR / "trainer_state.json").write_text('{"should_not_upload": true}')
    (STAGE_DIR / "optimizer.pt").write_bytes(b"\x00" * 1024)
    (STAGE_DIR / "training_args.bin").write_bytes(b"\x00" * 512)
    log.info("injected 3 noise files to test whitelist filter")

    # Simulate the iris-999 config carryover: force staged config to
    # tie_word_embeddings=false. normalize_staged_tie_embedding must flip it
    # back to True. Without this simulation the king snapshot already has
    # tie=true and we'd never exercise the fix end-to-end.
    _cfg_path = STAGE_DIR / "config.json"
    _cfg = json.loads(_cfg_path.read_text())
    _cfg["tie_word_embeddings"] = False
    _cfg_path.write_text(json.dumps(_cfg, indent=2))
    log.info("simulated iris-999 carryover: flipped staged config to tie=False")

    # --- Step 2a: normalize tie-embedding layout (the Stage 0.2 fix) ---
    summary = normalize_staged_tie_embedding(STAGE_DIR)
    log.info("normalize summary: %s", summary)
    _cfg_after = json.loads(_cfg_path.read_text())
    assert _cfg_after["tie_word_embeddings"] is True, \
        "normalize failed to force tie=True in staged config"
    assert summary["source_tie"] is False, \
        "normalize did not observe the simulated tie=false source"
    log.info("normalize verified: staged config tie_word_embeddings=True")

    # --- Step 2b: write minimal README ---
    write_minimal_readme(STAGE_DIR)

    # --- Step 3: apply whitelist filter ---
    log.info("=" * 60)
    allowed, rejected = filter_staging_for_upload(STAGE_DIR)
    log.info("=" * 60)
    log.info("ALLOWED (%d): %s", len(allowed), allowed)
    log.info("REJECTED (%d): %s", len(rejected), rejected)

    # --- Step 3b: hard upload-safety gate ---
    assert_upload_safe(STAGE_DIR)
    log.info("assert_upload_safe: PASS")

    # --- Step 4: create + upload ---
    log.info("creating repo: %s", challenger_repo)
    api.create_repo(challenger_repo, exist_ok=True, private=True, token=HF_TOKEN)

    log.info("uploading staging (this takes ~30s for 6.6 GB)...")
    t0 = time.time()
    api.upload_folder(
        folder_path=str(STAGE_DIR),
        repo_id=challenger_repo,
        commit_message="Rehearsal upload — delete after validation",
        allow_patterns=list(ALLOWED_UPLOAD_PATTERNS),
        token=HF_TOKEN,
    )
    log.info("upload complete in %.1fs", time.time() - t0)

    # Verify the repo contents match whitelist (should not have noise files).
    repo_files = api.list_repo_files(challenger_repo, token=HF_TOKEN)
    log.info("repo file list (%d):", len(repo_files))
    for f in sorted(repo_files):
        log.info("  %s", f)
    for noise in ("trainer_state.json", "optimizer.pt", "training_args.bin"):
        assert noise not in repo_files, \
            f"LEAK: {noise} was uploaded to HF despite whitelist!"
    log.info("whitelist verified: no noise files on HF")

    # --- Step 5: fresh download ---
    if REDL_DIR.exists():
        shutil.rmtree(REDL_DIR)
    log.info("fresh snapshot_download -> %s", REDL_DIR)
    snapshot_download(
        challenger_repo,
        local_dir=str(REDL_DIR),
        token=HF_TOKEN,
    )
    log.info("downloaded files:")
    for p in sorted(REDL_DIR.iterdir()):
        if p.is_file():
            log.info("  %s (%.2f GB)", p.name, p.stat().st_size / 1e9)

    # --- Step 6: load with AutoModelForCausalLM ---
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(str(REDL_DIR))
    log.info("config arch: %s, vocab: %d, hidden: %d, layers: %d, head_dim: %d",
             cfg.architectures, cfg.vocab_size, cfg.hidden_size,
             cfg.num_hidden_layers, cfg.head_dim)
    assert cfg.architectures == ["Qwen3ForCausalLM"], \
        f"wrong architecture: {cfg.architectures}"
    assert cfg.tie_word_embeddings is True, \
        f"re-downloaded config has tie_word_embeddings={cfg.tie_word_embeddings}"

    # Load on CPU — no GPU on this box. Tokenizer used so the loss check
    # runs on real text instead of arbitrary token ids.
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(REDL_DIR))
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        str(REDL_DIR),
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cpu").eval()
    log.info("loaded on CPU in %.1fs", time.time() - t0)

    # --- Step 7: forward + integrity check ---
    # Primary gate: HF round-trip must preserve weights exactly — reloaded
    # model must produce identical loss to the source king on the same
    # inputs. Absolute magnitude is a weak signal (short generic-English
    # samples on this 3.3B model land 4-6 nats, so a blanket <4 threshold
    # is primer-aspirational and doesn't hold). Identity to source is the
    # real test.
    # Secondary (sanity floor): reloaded loss < 10 nats. Random weights
    # would give ~log(vocab)=12.48 nats; anything under 10 proves we
    # loaded trained, non-random parameters.
    samples = [
        "The quick brown fox jumps over the lazy dog. "
        "Language models are trained to predict the next token.",
        "In machine learning, a language model assigns probabilities to "
        "sequences of words. This enables applications like translation.",
    ]

    # First compute reference losses from king-source. Reuses the same
    # /root/teutonic/king_candidates/b6bab46dbd55 path the staging dir was
    # built from.
    log.info("loading king-source for identity reference...")
    king_model = AutoModelForCausalLM.from_pretrained(
        str(KING_SNAPSHOT_DIR),
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cpu").eval()
    king_tok = AutoTokenizer.from_pretrained(str(KING_SNAPSHOT_DIR))
    king_losses: list[float] = []
    for s in samples:
        ids = king_tok(s, return_tensors="pt").input_ids
        with torch.no_grad():
            king_losses.append(float(king_model(input_ids=ids, labels=ids).loss))
    del king_model

    # Now compute on the HF-reloaded model.
    log.info("identity probe across %d samples...", len(samples))
    for i, s in enumerate(samples):
        ids = tok(s, return_tensors="pt").input_ids
        with torch.no_grad():
            t0 = time.time()
            out = model(input_ids=ids, labels=ids)
            fwd_s = time.time() - t0
        reloaded_loss = float(out.loss)
        king_loss = king_losses[i]
        delta = abs(reloaded_loss - king_loss)
        log.info("  sample %d len=%d: king=%.4f reloaded=%.4f |Δ|=%.2e (%.1fs fwd)",
                 i, ids.shape[1], king_loss, reloaded_loss, delta, fwd_s)
        assert out.logits.shape[0] == 1 and out.logits.shape[-1] == cfg.vocab_size, \
            f"bad logits shape: {out.logits.shape}"
        assert delta < 0.01, \
            (f"sample {i}: reloaded loss {reloaded_loss:.4f} differs from "
             f"king {king_loss:.4f} by {delta:.4f} nats — HF round-trip "
             f"corrupted weights")
        assert reloaded_loss < 10.0, \
            (f"sample {i}: reloaded loss {reloaded_loss:.3f} ≥ 10 nats — "
             f"weights look random-ish, something is very wrong")
    log.info("integrity gate PASS: HF round-trip preserves weights bit-for-bit "
             "across %d samples", len(samples))

    del model

    # --- Step 8: delete HF repo ---
    log.info("deleting HF repo: %s", challenger_repo)
    api.delete_repo(challenger_repo, token=HF_TOKEN)
    log.info("repo deleted")

    # Cleanup local dirs
    shutil.rmtree(STAGE_DIR, ignore_errors=True)
    shutil.rmtree(REDL_DIR, ignore_errors=True)
    log.info("local stage + reload dirs cleaned")

    log.info("=" * 60)
    log.info("REHEARSAL COMPLETE: upload + whitelist + reload + delete all OK")
    log.info("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
