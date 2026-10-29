#!/usr/bin/env bash
# Run the remaining ISIC ResNet18 seed-0 compression settings end-to-end:
# compress -> evaluate (test) -> paired bootstrap, for each setting in turn.
# base, q4, p70 already exist; this fills q8, q6, p30, p50 and the one-shot ablations.
# Results append to results/results.csv and results/stats.csv (append-only).
set -euo pipefail

CONFIG=configs/isic2019.yaml
MODEL=resnet18
SEED=0
SETTINGS=(q8 q6 p30 p50 p30_oneshot p50_oneshot p70_oneshot)

export PYTORCH_ENABLE_MPS_FALLBACK=1

for s in "${SETTINGS[@]}"; do
  echo "============================================================"
  echo "[$(date '+%H:%M:%S')] SETTING=$s  — compress"
  echo "============================================================"
  poetry run python scripts/compress.py --config "$CONFIG" --model "$MODEL" --seed "$SEED" --setting "$s"

  echo "[$(date '+%H:%M:%S')] SETTING=$s  — evaluate"
  poetry run python scripts/evaluate.py --config "$CONFIG" --model "$MODEL" --seed "$SEED" --setting "$s" --split test

  echo "[$(date '+%H:%M:%S')] SETTING=$s  — stats"
  poetry run python scripts/stats.py --config "$CONFIG" --model "$MODEL" --seed "$SEED" --setting "$s" --split test

  echo "[$(date '+%H:%M:%S')] SETTING=$s  — DONE"
done

echo "[$(date '+%H:%M:%S')] ALL SETTINGS COMPLETE"
