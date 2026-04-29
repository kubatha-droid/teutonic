"""Whitelist + minimal-README test for submit_trained.

Covers the leak-surface the user flagged: any file in the staging dir that
isn't on ALLOWED_UPLOAD_PATTERNS must be excluded, and README.md must be
overwritten with the minimal card before upload regardless of prior content.
"""

import os
import sys
import tempfile
from pathlib import Path

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

# Stub bittensor/hf_hub so submit_trained imports cleanly without those deps.
import types
for mod in ("bittensor", "huggingface_hub", "safetensors", "safetensors.torch"):
    if mod not in sys.modules:
        sys.modules[mod] = types.ModuleType(mod)

import submit_trained as st


def test_whitelist_allows_canonical_hf_layout():
    canonical = [
        "config.json", "generation_config.json",
        "model.safetensors", "model.safetensors.index.json",
        "tokenizer.model", "tokenizer.json", "tokenizer_config.json",
        "special_tokens_map.json", "README.md",
    ]
    for name in canonical:
        assert st._is_whitelisted(name), f"canonical file rejected: {name}"
    # Sharded safetensors
    assert st._is_whitelisted("model-00001-of-00003.safetensors")
    assert st._is_whitelisted("model-00002-of-00003.safetensors")
    print("  test_whitelist_allows_canonical_hf_layout OK")


def test_whitelist_rejects_leaky_files():
    leaks = [
        "trainer_state.json",
        "training_args.bin",
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
        "latest.json",
        "trajectory_fresh-from-king.jsonl",
        "first_losses.json",
        "reason.txt",
        "main.log",
        "submission_metadata.json",
        "checkpoint-1000/state.pt",
        ".pyc",
        "wandb",
        "tokenizer_README.md",   # near-miss against 'tokenizer.model' wildcard-looking
        "README.backup",          # near-miss against README.md
    ]
    for name in leaks:
        assert not st._is_whitelisted(name), \
            f"leak file was allowed (SHOULD BE REJECTED): {name}"
    print("  test_whitelist_rejects_leaky_files OK")


def test_filter_staging_returns_correct_partition():
    with tempfile.TemporaryDirectory() as td:
        stage = Path(td)
        # Allowed set
        for name in ("config.json", "model.safetensors",
                     "tokenizer.json", "README.md",
                     "model-00001-of-00002.safetensors"):
            (stage / name).write_bytes(b"x")
        # Leak set
        for name in ("trainer_state.json", "optimizer.pt",
                     "training_args.bin", "first_losses.json"):
            (stage / name).write_bytes(b"x")
        # Directory (should be rejected)
        (stage / "subdir").mkdir()
        (stage / "subdir" / "inner.txt").write_bytes(b"x")

        allowed, rejected = st.filter_staging_for_upload(stage)
        assert set(allowed) == {
            "config.json", "model.safetensors",
            "tokenizer.json", "README.md",
            "model-00001-of-00002.safetensors",
        }, f"allowed mismatch: {allowed}"
        # rejected names include the directory (suffix "/")
        assert "trainer_state.json" in rejected
        assert "optimizer.pt" in rejected
        assert "training_args.bin" in rejected
        assert "first_losses.json" in rejected
        assert any(r.endswith("/") for r in rejected), \
            "directory was not flagged as rejected"
    print("  test_filter_staging_returns_correct_partition OK")


def test_write_minimal_readme_overwrites_existing():
    with tempfile.TemporaryDirectory() as td:
        stage = Path(td)
        (stage / "README.md").write_text(
            "# Leaky README\n\n## Training notes\n- loss=2.51 at step 5000\n"
            "- teacher=google/gemma-4-26B-A4B\n"
        )
        st.write_minimal_readme(stage)
        final = (stage / "README.md").read_text()
        assert final == st.MINIMAL_README, \
            f"README not overwritten cleanly:\n{final!r}"
        assert "loss" not in final
        assert "teacher" not in final
        assert "training" not in final.lower()
    print("  test_write_minimal_readme_overwrites_existing OK")


def test_minimal_readme_content():
    """The minimal card is a two-field frontmatter — nothing else. Any
    addition here is a deliberate change that needs review."""
    assert st.MINIMAL_README == (
        "---\n"
        "license: apache-2.0\n"
        "library_name: transformers\n"
        "---\n"
    )
    print("  test_minimal_readme_content OK")


if __name__ == "__main__":
    test_whitelist_allows_canonical_hf_layout()
    test_whitelist_rejects_leaky_files()
    test_filter_staging_returns_correct_partition()
    test_write_minimal_readme_overwrites_existing()
    test_minimal_readme_content()
    print("all pass")
