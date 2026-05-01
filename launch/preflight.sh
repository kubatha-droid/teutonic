#!/usr/bin/env bash
# Preflight checks. Sourced by launch_run.sh. Exits non-zero on any failure.
set -e

PORT="${1:-29500}"
MIN_DISK_GB="${2:-80}"

echo "[preflight] $(date -u +%H:%M:%S) starting"

# 1. No train_v1 procs alive (CUDA-app match avoids self-grep false positives)
NV_PROCS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
if [ "$NV_PROCS" -gt 0 ]; then
    echo "[preflight] FAIL: $NV_PROCS CUDA proc(s) on GPUs"
    nvidia-smi --query-compute-apps=pid,name --format=csv,noheader
    exit 1
fi

# 2. Master port free
if ss -ltn 2>/dev/null | grep -q ":$PORT "; then
    echo "[preflight] FAIL: port $PORT in use"
    ss -ltnp | grep ":$PORT "
    exit 1
fi

# 3. GPUs idle
GPU_USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END {print s}')
if [ "$GPU_USED" -gt 1000 ]; then
    echo "[preflight] FAIL: GPUs not idle, total MiB=$GPU_USED"
    exit 1
fi

# 4. Signals dir clean (no REQUEST_STOP residue)
if ls /persistent/teutonic_run/signals/REQUEST_* /persistent/teutonic_run/*/signals/REQUEST_* 2>/dev/null | grep -q .; then
    echo "[preflight] FAIL: signals dir not empty"
    ls -la /persistent/teutonic_run/signals/
    exit 1
fi

# 5. Disk free >= threshold
DISK_FREE=$(df -BG / | tail -1 | awk '{print $4}' | tr -d 'G')
if [ "$DISK_FREE" -lt "$MIN_DISK_GB" ]; then
    echo "[preflight] FAIL: disk low, ${DISK_FREE}G < ${MIN_DISK_GB}G"
    exit 1
fi

# 6. R2 env present (must be sourced before calling preflight)
for v in R2_ACCOUNT_ID R2_ACCESS_KEY_ID R2_SECRET_ACCESS_KEY R2_BUCKET; do
    if [ -z "${!v}" ]; then
        echo "[preflight] FAIL: $v not set in env"
        exit 1
    fi
done

echo "[preflight] OK"
