#!/usr/bin/env bash
# Resumable, idempotent full-matrix run for one (dataset, model, seed):
#   train baseline -> compress + evaluate + stats for every setting.
#
# Safe to relaunch after a sleep/interruption: each step is skipped if already done.
#   - baseline/compressed checkpoints: skipped if checkpoints/<run_id>.pt exists
#   - evaluate+stats: skipped if <run_id> already has rows in results.csv (append-only,
#     so we must never re-append)
#
# Usage: bash scripts/run_seed.sh <seed> [model] [config]
set -euo pipefail

SEED="${1:?usage: run_seed.sh <seed> [model] [config]}"
MODEL="${2:-resnet18}"
CONFIG="${3:-configs/isic2019.yaml}"
DATASET="$(poetry run python -c "import yaml,sys; print(yaml.safe_load(open('$CONFIG'))['dataset'])")"
RESULTS="results/results.csv"
SETTINGS=(q8 q6 q4 p30 p50 p70 p30_oneshot p50_oneshot p70_oneshot)

export PYTORCH_ENABLE_MPS_FALLBACK=1

logged() {  # 0 if run_id already has rows in results.csv
  [ -f "$RESULTS" ] && cut -d, -f1 "$RESULTS" | grep -qx "$1"
}

run_eval_stats() {  # $1 = setting
  local rid="${DATASET}_${MODEL}_${1}_s${SEED}"
  if logged "$rid"; then
    echo "[$(date '+%H:%M:%S')] SKIP eval/stats (already logged): $rid"
    return
  fi
  echo "[$(date '+%H:%M:%S')] $rid — evaluate"
  poetry run python scripts/evaluate.py --config "$CONFIG" --model "$MODEL" --seed "$SEED" --setting "$1" --split test
  echo "[$(date '+%H:%M:%S')] $rid — stats"
  poetry run python scripts/stats.py --config "$CONFIG" --model "$MODEL" --seed "$SEED" --setting "$1" --split test
}

echo "############ SEED $SEED  MODEL $MODEL  DATASET $DATASET ############"

# --- baseline ---
BASE_CKPT="checkpoints/${DATASET}_${MODEL}_base_s${SEED}.pt"
if [ -f "$BASE_CKPT" ]; then
  echo "[$(date '+%H:%M:%S')] SKIP train (checkpoint exists): $BASE_CKPT"
else
  echo "[$(date '+%H:%M:%S')] train baseline seed $SEED"
  poetry run python scripts/train.py --config "$CONFIG" --model "$MODEL" --seed "$SEED"
fi
# baseline eval/stats has no separate 'base' bootstrap (comp vs base); just evaluate+log.
if logged "${DATASET}_${MODEL}_base_s${SEED}"; then
  echo "[$(date '+%H:%M:%S')] SKIP baseline evaluate (already logged)"
else
  echo "[$(date '+%H:%M:%S')] baseline — evaluate"
  poetry run python scripts/evaluate.py --config "$CONFIG" --model "$MODEL" --seed "$SEED" --setting base --split test
fi

# --- compression settings ---
for s in "${SETTINGS[@]}"; do
  CKPT="checkpoints/${DATASET}_${MODEL}_${s}_s${SEED}.pt"
  if [ -f "$CKPT" ]; then
    echo "[$(date '+%H:%M:%S')] SKIP compress (checkpoint exists): $CKPT"
  else
    echo "[$(date '+%H:%M:%S')] $s — compress"
    poetry run python scripts/compress.py --config "$CONFIG" --model "$MODEL" --seed "$SEED" --setting "$s"
  fi
  run_eval_stats "$s"
done

echo "[$(date '+%H:%M:%S')] SEED $SEED COMPLETE"
