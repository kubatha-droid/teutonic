#!/usr/bin/env bash
# 20-step dry-run v11 (R2 config). Changes from v10:
#   - --king-anchor-beta 0 (disables king_frozen load + forward + anchor loss)
#   - no --gradient-checkpointing (flag now defaults OFF)
#   - --stop-at-step 20 (faster validation cycle)
# Keeps: mb=8 accum=4, compile ON, teacher tp=1, starting king seed429/Teutonic-III-9.
set -euo pipefail

source /root/env.sh
cd /root/teutonic

mkdir -p /root/teutonic/distill_v1/dryrun

KING_DIR=/root/teutonic/king_candidates/b6bab46dbd55

.venv/bin/torchrun --nproc_per_node=8 train_v1.py \
    --phase fresh-from-king \
    --king-dir "$KING_DIR" \
    --out-dir /root/teutonic/distill_v1/dryrun \
    --teacher-path /root/.cache/huggingface/hub/models--google--gemma-4-26B-A4B/snapshots/64143b04706fadeb2f8ac198f7ecab57b94b1e0b \
    --teacher-fallback-path /root/.cache/huggingface/hub/models--google--gemma-4-E4B/snapshots/7aa32e6889efd6300124851b164f8b364314c3d8 \
    --teacher-tp 1 \
    --total-tokens 3000000000 \
    --stop-at-step 20 \
    --warmup-tokens 50000000 \
    --peak-lr 2e-5 --min-lr 2e-6 \
    --schedule wsd --cooldown-tokens 600000000 \
    --micro-batch 8 --accum 4 \
    --distill-alpha 0.9 --distill-temp 2.0 \
    --king-anchor-beta 0 --king-anchor-temp 1.0 \
    --topk-teacher 64 \
    --logit-dtype-softmax fp32 \
    --ema-decay 0.9995 --ema-device cpu \
    --full-ckpt-every-tokens 10000000 \
    --submission-ckpt-every-tokens 10000000 \
    --keep-last-n-full 3 --keep-last-n-submissions 4 \
    --attn-impl sdpa --use-compile --no-liger \
    --bos-prepend \
    --no-gradient-checkpointing \
    --prefetch-ahead 6 \
    --log-every 5 --log-every-timer 10 \
    2>&1 | tee -a /root/teutonic/distill_v1/dryrun/main.log
