#!/usr/bin/env bash
# Run the Tier 1 bisection: 5 configs sequentially, ~15 min total.
#
# Each config runs 10 warmup + 50 timed steps on the same shard.
# Results written to ~/teutonic/bench_results/<tag>.json
#
# Usage (from ~/teutonic):
#   bash run_bisection.sh 2>&1 | tee bench_bisect.log
set -e

cd ~/teutonic
source .venv/bin/activate

SHARD=~/teutonic/shards/sweep/shard_000333.npy
OUT=~/teutonic/bench_results
mkdir -p "$OUT"

run_one() {
    local tag=$1
    local cfg=$2
    echo ""
    echo "================================================================"
    echo "RUN: tag=$tag config=$cfg  ($(date +%H:%M:%S))"
    echo "================================================================"
    torchrun --standalone --nproc_per_node=8 bench_tier1_flags.py \
        --shard "$SHARD" --config "$cfg" --tag "$tag" --out-dir "$OUT" \
        2>&1 | tail -40
    echo ""
}

# Order: cheapest/most-informative first.
# Sweep-like is the reference point (reproduces sweep config ≈ 350K).
run_one A sweep-like
run_one B tier1
run_one C no-liger
run_one D full-shard
run_one E ckpt-on
run_one F no-nosync

echo ""
echo "================================================================"
echo "ALL RUNS COMPLETE. Summary:"
echo "================================================================"
python - <<'EOF'
import json
from pathlib import Path
out_dir = Path.home() / "teutonic" / "bench_results"
rows = []
for p in sorted(out_dir.glob("*.json")):
    d = json.load(open(p))
    rows.append((d["tag"], d["config"], d["median_tok_s"], d["peak_mem_gb"],
                 d["first_timed_loss"], d["last_timed_loss"]))
print(f"{'tag':<4} {'config':<12} {'tok/s':>10} {'mem_gb':>8} {'loss0':>8} {'lossN':>8}")
print("-" * 56)
for tag, cfg, toks, mem, l0, lN in rows:
    print(f"{tag:<4} {cfg:<12} {toks:>10,.0f} {mem:>8.1f} {l0:>8.4f} {lN:>8.4f}")
EOF
