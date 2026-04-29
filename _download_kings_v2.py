import os
from huggingface_hub import HfApi, snapshot_download

api = HfApi(token=os.environ["HF_TOKEN"])

cands_input = [
    ("seed429/Teutonic-III-9",          "b6bab46dbd55cd4cbbc1fc1f7d48ba7bbf321644"),
    ("mastertensor/Teutonic-III-c3",    None),
    ("iotaminer/Teutonic-III-sn3iris1", None),
]

resolved = []
for repo, rev in cands_input:
    if rev is None:
        rev = api.model_info(repo).sha
    resolved.append((repo, rev))
    print(f"RESOLVED: {repo}@{rev[:12]}", flush=True)

for repo, rev in resolved:
    dst = f"/root/teutonic/king_candidates/{rev[:12]}"
    print(f"DL  {repo}@{rev[:12]}  ->  {dst}", flush=True)
    snapshot_download(
        repo, revision=rev, local_dir=dst,
        token=os.environ["HF_TOKEN"],
        allow_patterns=["*.safetensors", "config.json",
                        "generation_config.json",
                        "tokenizer*", "special_tokens*"],
    )
    print(f"OK  {repo}", flush=True)
