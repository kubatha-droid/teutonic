#!/usr/bin/env bash
# REAL 3B distillation run — R2 config (v11-validated).
#
# Differences from dry-run v11:
#   - out-dir: /root/teutonic/run_output (not /dryrun)
#   - stop-at-step removed; natural stop at --stop-at-tokens 3_000_000_000
#   - --full-ckpt-every-tokens 300_000_000 (primer value, not dry-run's 10M)
#   - --submission-ckpt-every-tokens 500_000_000 (primer value, not 10M)
#   - --log-every 10 --log-every-timer 20 (primer values, not dry-run's 5/10)
#
# R2 deviations from primer (locked after v11 validation):
#   - --micro-batch 8 --accum 4 (primer: mb=16 accum=2; changed for VRAM fit)
#   - --king-anchor-beta 0       (primer: 0.05; dropped for VRAM + throughput)
#   - --no-gradient-checkpointing (not in primer; kept OFF, R2 doesn't need it)
#
# Starting king: seed429/Teutonic-III-9 @ b6bab46dbd55... (user-chosen
# over dashboard's conanedoAI/Teutonic-III-25 for uniform-training).
#
# Runs inside tmux `distill_v1`. Detaches immediately; re-attach with
# `tmux attach -t distill_v1`.
set -euo pipefail

source /root/env.sh
cd /root/teutonic

mkdir -p /root/teutonic/run_output

KING_DIR=/root/teutonic/king_candidates/b6bab46dbd55

.venv/bin/torchrun --nproc_per_node=8 train_v1.py \
    --phase fresh-from-king \
    --king-dir "$KING_DIR" \
    --out-dir /root/teutonic/run_output \
    --teacher-path /root/.cache/huggingface/hub/models--google--gemma-4-26B-A4B/snapshots/64143b04706fadeb2f8ac198f7ecab57b94b1e0b \
    --teacher-fallback-path /root/.cache/huggingface/hub/models--google--gemma-4-E4B/snapshots/7aa32e6889efd6300124851b164f8b364314c3d8 \
    --teacher-tp 1 \
    --total-tokens 3000000000 \
    --stop-at-tokens 3000000000 \
    --warmup-tokens 50000000 \
    --peak-lr 2e-5 --min-lr 2e-6 \
    --schedule wsd --cooldown-tokens 600000000 \
    --micro-batch 8 --accum 4 \
    --distill-alpha 0.9 --distill-temp 2.0 \
    --king-anchor-beta 0 --king-anchor-temp 1.0 \
    --topk-teacher 64 \
    --logit-dtype-softmax fp32 \
    --ema-decay 0.9995 --ema-device cpu \
    --full-ckpt-every-tokens 36000000 \
    --submission-ckpt-every-tokens 500000000 \
    --keep-last-n-full 3 --keep-last-n-submissions 4 \
    --attn-impl sdpa --use-compile --no-liger \
    --bos-prepend \
    --no-gradient-checkpointing \
    --log-every 10 --log-every-timer 20 \
    2>&1 | tee -a /root/teutonic/run_output/main.log
