#!/usr/bin/env bash
# Run the full matrix for seeds 1 and 2 (replication, Section 8) for one model.
# Delegates to the resumable run_seed.sh, so relaunching after an interruption
# resumes exactly where it stopped. Seed 0 is assumed already complete.
#
# Usage: bash scripts/run_seeds_1_2.sh [model] [config]
set -euo pipefail

MODEL="${1:-resnet18}"
CONFIG="${2:-configs/isic2019.yaml}"

for seed in 1 2; do
  bash scripts/run_seed.sh "$seed" "$MODEL" "$CONFIG"
done
echo "[$(date '+%H:%M:%S')] SEEDS 1 AND 2 COMPLETE ($MODEL)"
