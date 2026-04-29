#!/usr/bin/env bash
# Resume from /root/teutonic/run_output/latest.json (step 412 / 216M tokens).
#
# After hardware swap on 95.133.252.44 (2026-04-23 ~19:00 UTC), the OS disk
# was remounted on fresh hardware. All ckpts + code + env preserved. Loss:
# ~24 min of training between last save (step 412, 18:55 UTC) and host
# failure at ~19:15 UTC.
#
# Changes from launch_3B_real.sh:
#   - --phase resume (was fresh-from-king)
#   - --weight-decay 0.01 explicit (default under fresh-from-king is 0.01,
#     but default under resume is 0.1; optimizer.state_dict restores the
#     correct wd from the ckpt's param_groups, but we set it explicitly
#     for belt-and-suspenders so the optimizer init matches before load).
# Everything else: identical R2 config.
set -euo pipefail

source /root/env.sh
cd /root/teutonic

KING_DIR=/root/teutonic/king_candidates/b6bab46dbd55

.venv/bin/torchrun --nproc_per_node=8 train_v1.py \
    --phase resume \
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
    --weight-decay 0.01 \
    --full-ckpt-every-tokens 36000000 \
    --submission-ckpt-every-tokens 500000000 \
    --keep-last-n-full 3 --keep-last-n-submissions 4 \
    --attn-impl sdpa --use-compile --no-liger \
    --bos-prepend \
    --no-gradient-checkpointing \
    --log-every 10 --log-every-timer 20 \
    2>&1 | tee -a /root/teutonic/run_output/main.log
