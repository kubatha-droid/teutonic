import os
from huggingface_hub import snapshot_download

cands = [
    ("conanedoAI/Teutonic-III-25",      "cfb1d37bf7e8f23f999cfdffaa1840de663f20b8"),
    ("ClarenceDan/Teutonic-III-A5505",  "91a0bbd0c6f8"),
    ("seed429/Teutonic-III-5",          "e24a564d6713"),
]
for repo, rev in cands:
    dst = f"/root/teutonic/king_candidates/{rev[:12]}"
    print(f"DL  {repo}@{rev[:12]}  ->  {dst}", flush=True)
    snapshot_download(
        repo,
        revision=rev,
        local_dir=dst,
        token=os.environ["HF_TOKEN"],
        allow_patterns=["*.safetensors", "config.json",
                        "generation_config.json",
                        "tokenizer*", "special_tokens*"],
    )
    print(f"OK  {repo}", flush=True)
