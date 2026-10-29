#!/usr/bin/env bash
# Run the full ISIC ResNet18 matrix for seeds 1 and 2 (replication, Section 8).
# Delegates to the resumable run_seed.sh, so relaunching after an interruption
# resumes exactly where it stopped. Seed 0 is already complete.
set -euo pipefail

for seed in 1 2; do
  bash scripts/run_seed.sh "$seed" resnet18 configs/isic2019.yaml
done
echo "[$(date '+%H:%M:%S')] SEEDS 1 AND 2 COMPLETE"
