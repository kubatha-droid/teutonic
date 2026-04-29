#!/bin/bash
# Run eval_vs_king.py on a remote machine so training on templar is not
# disrupted. Copies the challenger .safetensors once, then runs the eval
# there. Assumes the remote has ~/teutonic with the same repo layout
# (eval_torch.py, shard_loader.py, eval_shards.json, .venv/) and env vars
# for R2/DS access.
#
# Usage:
#   remote_eval.sh <REMOTE_HOST> <CHALLENGER_PATH_ON_TEMPLAR> [EXTRA_EVAL_ARGS...]
#
# Example:
#   remote_eval.sh root@debug.box \
#       /root/teutonic/main_run_50b/submissions/step_0009000.safetensors \
#       --n 20000 --eval-shard-id 472
#
# The first positional arg is the ssh target. The second is the absolute
# path to the challenger file on templar. Remaining args pass straight
# through to eval_vs_king.py on the remote side.
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "usage: $0 <REMOTE> <CHALLENGER_PATH> [EXTRA_EVAL_ARGS...]" >&2
    exit 2
fi

REMOTE="$1"
CHAL="$2"
shift 2

CHAL_NAME=$(basename "$CHAL")
REMOTE_CHAL="/tmp/$CHAL_NAME"

echo "[remote_eval] copying $CHAL -> $REMOTE:$REMOTE_CHAL"
scp "$CHAL" "$REMOTE:$REMOTE_CHAL"

echo "[remote_eval] running eval_vs_king.py on $REMOTE"
# shellcheck disable=SC2029
ssh "$REMOTE" "source ~/env.sh && cd ~/teutonic && \
    .venv/bin/python eval_vs_king.py \
        --challenger-path $REMOTE_CHAL \
        $*"

echo "[remote_eval] cleaning remote file"
ssh "$REMOTE" "rm -f $REMOTE_CHAL"
