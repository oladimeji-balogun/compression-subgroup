#!/usr/bin/env bash
# Resumable ft0 control runs (no pruning, then the identical +FT fine-tune):
#   compress (ft0) -> evaluate -> stats vs the same-seed baseline, per model and seed.
#
# Safe to relaunch after an interruption: each step is skipped if already done.
#   - compress: skipped if checkpoints/<run_id>.pt exists
#   - evaluate: skipped if <run_id> already has rows in results.csv (append-only)
#   - stats:    skipped if <run_id> is already a compressed_run in stats.csv
# Requires the baseline checkpoint and baseline predictions of each seed.
#
# Usage: bash scripts/run_ft0.sh [config] [models...]
set -euo pipefail

CONFIG="${1:-configs/isic2019.yaml}"
shift || true
if [ "$#" -gt 0 ]; then MODELS=("$@"); else MODELS=(resnet18 mobilenetv3_small); fi
SEEDS=(0 1 2)
SETTING=ft0
DATASET="$(poetry run python -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['dataset'])")"
RESULTS="results/results.csv"
STATS="results/stats.csv"

export PYTORCH_ENABLE_MPS_FALLBACK=1

logged() {  # 0 if run_id already has rows in results.csv
  [ -f "$RESULTS" ] && cut -d, -f1 "$RESULTS" | grep -qx "$1"
}

stats_logged() {  # 0 if run_id already appears as a compressed_run in stats.csv
  [ -f "$STATS" ] && grep -q ",$1," "$STATS"
}

for MODEL in "${MODELS[@]}"; do
  for SEED in "${SEEDS[@]}"; do
    RID="${DATASET}_${MODEL}_${SETTING}_s${SEED}"
    echo "############ $RID ############"
    if [ -f "checkpoints/${RID}.pt" ]; then
      echo "[$(date '+%H:%M:%S')] SKIP compress (checkpoint exists): $RID"
    else
      echo "[$(date '+%H:%M:%S')] $RID — compress (fine-tune, no pruning)"
      poetry run python scripts/compress.py --config "$CONFIG" --model "$MODEL" --seed "$SEED" --setting "$SETTING"
    fi
    if logged "$RID"; then
      echo "[$(date '+%H:%M:%S')] SKIP evaluate (already logged): $RID"
    else
      echo "[$(date '+%H:%M:%S')] $RID — evaluate"
      poetry run python scripts/evaluate.py --config "$CONFIG" --model "$MODEL" --seed "$SEED" --setting "$SETTING" --split test
    fi
    if stats_logged "$RID"; then
      echo "[$(date '+%H:%M:%S')] SKIP stats (already logged): $RID"
    else
      echo "[$(date '+%H:%M:%S')] $RID — stats"
      poetry run python scripts/stats.py --config "$CONFIG" --model "$MODEL" --seed "$SEED" --setting "$SETTING" --split test
    fi
  done
done
echo "[$(date '+%H:%M:%S')] FT0 RUNS COMPLETE"
