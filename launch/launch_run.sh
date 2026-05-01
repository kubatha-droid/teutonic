#!/usr/bin/env bash
# Single launcher. All future training relays invoke ONLY this script.
# Defends against:
#   - SSH-dispatch race (flock prevents concurrent invocation)
#   - Stale buffered dispatch (GO file mtime check)
#   - Shape drift (params loaded from versioned config, not inline CLI args)
#   - Phantom on busy GPUs/port (preflight)

set -euo pipefail

LAUNCH_DIR="/persistent/teutonic_run/launch"
LOCK_FILE="${LAUNCH_DIR}/.launcher.lock"
GO_FILE="${LAUNCH_DIR}/GO"
CONFIG_FILE="${LAUNCH_DIR}/run_config.json"
LAUNCH_LOG="${LAUNCH_DIR}/launcher.log"

GO_MAX_AGE=600
GO_WAIT_TIMEOUT=60

log() { echo "[launcher $(date -u +%H:%M:%S)] $*" | tee -a "$LAUNCH_LOG"; }

exec 200>"$LOCK_FILE"
if ! flock -n 200; then
    log "ABORT: another launcher holds the lock"
    exit 2
fi
log "lock acquired pid=$$"

log "waiting up to ${GO_WAIT_TIMEOUT}s for GO at $GO_FILE"
for i in $(seq 1 $GO_WAIT_TIMEOUT); do
    if [ -f "$GO_FILE" ]; then break; fi
    sleep 1
done

if [ ! -f "$GO_FILE" ]; then
    log "ABORT: no GO file after ${GO_WAIT_TIMEOUT}s"
    exit 0
fi

GO_AGE=$(( $(date +%s) - $(stat -c %Y "$GO_FILE") ))
if [ "$GO_AGE" -gt "$GO_MAX_AGE" ]; then
    log "ABORT: GO file is ${GO_AGE}s old (>${GO_MAX_AGE}s) — stale"
    exit 3
fi

GO_CONTENT=$(cat "$GO_FILE")
rm -f "$GO_FILE"
log "GO consumed (age=${GO_AGE}s, content=$GO_CONTENT)"

if [ ! -f "$CONFIG_FILE" ]; then
    log "ABORT: $CONFIG_FILE missing"
    exit 4
fi

if [ -f /persistent/teutonic_run/.r2_env ]; then
    set -a
    source /persistent/teutonic_run/.r2_env
    set +a
else
    log "ABORT: .r2_env missing"
    exit 5
fi

if ! bash "${LAUNCH_DIR}/preflight.sh" 29500 80; then
    log "ABORT: preflight failed"
    exit 6
fi

KING_REPO=$(jq -r '.king_repo' "$CONFIG_FILE")
KING_REV=$(jq -r '.king_revision' "$CONFIG_FILE")
TOTAL_TOK=$(jq -r '.total_tokens' "$CONFIG_FILE")
WARMUP_TOK=$(jq -r '.warmup_tokens' "$CONFIG_FILE")
COOLDOWN_TOK=$(jq -r '.cooldown_tokens' "$CONFIG_FILE")
STOP_TOK=$(jq -r '.stop_at_tokens' "$CONFIG_FILE")
FULL_CKPT=$(jq -r '.full_ckpt_every_tokens' "$CONFIG_FILE")
SUB_CKPT=$(jq -r '.submission_ckpt_every_tokens' "$CONFIG_FILE")
MB=$(jq -r '.micro_batch' "$CONFIG_FILE")
GA=$(jq -r '.grad_accum' "$CONFIG_FILE")
PEAK_LR=$(jq -r '.peak_lr' "$CONFIG_FILE")
PHASE=$(jq -r '.phase' "$CONFIG_FILE")
OUT_DIR=$(jq -r '.out_dir' "$CONFIG_FILE")
LOG_FILE=$(jq -r '.log_file' "$CONFIG_FILE")
RUN_TAG=$(jq -r '.run_tag' "$CONFIG_FILE")

log "config: tag=$RUN_TAG king=$KING_REPO@$KING_REV total=${TOTAL_TOK} warmup=${WARMUP_TOK} cooldown=${COOLDOWN_TOK} lr=$PEAK_LR phase=$PHASE"

cd /root/teutonic
source .venv/bin/activate

log "launching torchrun (out=$OUT_DIR log=$LOG_FILE)"
nohup torchrun --nproc_per_node=8 --master_port=29500 \
  train_v1.py \
  --king-repo "$KING_REPO" \
  --king-revision "$KING_REV" \
  --total-tokens "$TOTAL_TOK" \
  --warmup-tokens "$WARMUP_TOK" \
  --cooldown-tokens "$COOLDOWN_TOK" \
  --stop-at-tokens "$STOP_TOK" \
  --full-ckpt-every-tokens "$FULL_CKPT" \
  --submission-ckpt-every-tokens "$SUB_CKPT" \
  --micro-batch "$MB" --grad-accum "$GA" \
  --peak-lr "$PEAK_LR" \
  --phase "$PHASE" \
  --out-dir "$OUT_DIR" \
  > "$LOG_FILE" 2>&1 & disown

LAUNCH_PID=$!
log "torchrun launched pid=$LAUNCH_PID tag=$RUN_TAG"
