#!/bin/bash
# Train one tutor on a single 4-GPU node.
#   bash scripts/train.sh v2-userlm-w0.25
# The config (config/train_rl/<name>.yaml) puts the tutor's vLLM engine on GPU 0
# and the student and judge on GPU 3; training runs on GPUs 1 and 2.
# Checkpoints go to runs/<name>/; the selected checkpoint is runs/<name>/best.
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=${1:?usage: scripts/train.sh <config name>}
TRAIN_GPUS=${TRAIN_GPUS:-1,2}
LOGDIR=${LOGDIR:-logs/train/$CFG}; mkdir -p "$LOGDIR"

python train_server.py --config-name "$CFG" > "$LOGDIR/server.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT INT TERM
until grep -q "Uvicorn running" "$LOGDIR/server.log" 2>/dev/null; do
  kill -0 $SERVER_PID 2>/dev/null || { echo "server exited:"; tail -40 "$LOGDIR/server.log"; exit 1; }
  sleep 10
done

CUDA_VISIBLE_DEVICES=$TRAIN_GPUS PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
accelerate launch --config_file config/deepspeed/zero3_2GPU.yaml \
  train_rl_engagement.py --config-name "$CFG" 2>&1 | tee "$LOGDIR/train.log"
