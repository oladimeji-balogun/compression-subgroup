#!/usr/bin/env bash
# Resumable D19 sensitivity run: final-epoch baseline (`last`) + compression settings,
# for every model and seed listed under `sensitivity:` in configs/experiment.yaml.
#
# Resumable at every level, so it can be stopped and restarted at any time:
#   - training resumes from the last finished epoch (checkpoints/<run_id>.resume.pt);
#   - a checkpoint that exists (and has no pending resume file) is not rebuilt;
#   - evaluate is skipped if the run already has rows in results.csv, and stats is skipped
#     only if it already has rows in stats.csv (checked separately, so a stop between the
#     two steps never loses the bootstrap). Both files stay append-only.
#
# Stop:   touch .agents/tasks/STOP_SENSITIVITY   (clean exit after the current step), or
#         Ctrl-C / pkill -f run_sensitivity.sh   (immediate; resumes from the last epoch)
# Resume: bash scripts/run_sensitivity.sh [config]   (same command)
set -euo pipefail

CONFIG="${1:-configs/isic2019.yaml}"
EXP="$(dirname "$CONFIG")/experiment.yaml"
RESULTS="results/results.csv"
cfg() { poetry run python -c "import yaml; c=yaml.safe_load(open('$1')); print(' '.join(map(str, $2)))"; }
DATASET="$(cfg "$CONFIG" "[c['dataset']]")"
BASE="$(cfg "$EXP" "[c['sensitivity']['baseline_setting']]")"
read -r -a MODELS <<< "$(cfg "$EXP" "c['sensitivity']['models']")"
read -r -a SEEDS <<< "$(cfg "$EXP" "c['sensitivity']['seeds']")"
read -r -a SETTINGS <<< "$(cfg "$EXP" "c['sensitivity']['settings']")"

export PYTORCH_ENABLE_MPS_FALLBACK=1
ts() { date '+%H:%M:%S'; }
STATS="results/stats.csv"
STOP_FILE=".agents/tasks/STOP_SENSITIVITY"
logged() { [ -f "$RESULTS" ] && cut -d, -f1 "$RESULTS" | grep -qx "$1"; }
stats_logged() { [ -f "$STATS" ] && grep -q ",$1," "$STATS"; }
needs_train() { [ ! -f "checkpoints/$1.pt" ] || [ -f "checkpoints/$1.resume.pt" ]; }
stop_check() {
  if [ -f "$STOP_FILE" ]; then
    rm -f "$STOP_FILE"
    echo "[$(ts)] STOP file found: exiting cleanly. Rerun this script to resume."
    exit 0
  fi
}

for MODEL in "${MODELS[@]}"; do
  for SEED in "${SEEDS[@]}"; do
    echo "############ $DATASET $MODEL seed $SEED (baseline family: $BASE) ############"
    BASE_RID="${DATASET}_${MODEL}_${BASE}_s${SEED}"
    stop_check
    if ! needs_train "$BASE_RID"; then
      echo "[$(ts)] SKIP train (checkpoint exists): $BASE_RID"
    else
      echo "[$(ts)] $BASE_RID — train (--selection $BASE; resumes if interrupted)"
      poetry run python scripts/train.py --config "$CONFIG" --model "$MODEL" --seed "$SEED" --selection "$BASE"
    fi
    stop_check
    if logged "$BASE_RID"; then
      echo "[$(ts)] SKIP evaluate (already logged): $BASE_RID"
    else
      echo "[$(ts)] $BASE_RID — evaluate"
      poetry run python scripts/evaluate.py --config "$CONFIG" --model "$MODEL" --seed "$SEED" --setting "$BASE" --split test
    fi
    for s in "${SETTINGS[@]}"; do
      ST="${BASE}_${s}"
      RID="${DATASET}_${MODEL}_${ST}_s${SEED}"
      stop_check
      if [ -f "checkpoints/${RID}.pt" ]; then
        echo "[$(ts)] SKIP compress (checkpoint exists): $RID"
      else
        echo "[$(ts)] $RID — compress"
        poetry run python scripts/compress.py --config "$CONFIG" --model "$MODEL" --seed "$SEED" --setting "$ST"
      fi
      if logged "$RID"; then
        echo "[$(ts)] SKIP evaluate (already logged): $RID"
      else
        echo "[$(ts)] $RID — evaluate"
        poetry run python scripts/evaluate.py --config "$CONFIG" --model "$MODEL" --seed "$SEED" --setting "$ST" --split test
      fi
      if stats_logged "$RID"; then
        echo "[$(ts)] SKIP stats (already logged): $RID"
      else
        echo "[$(ts)] $RID — stats"
        poetry run python scripts/stats.py --config "$CONFIG" --model "$MODEL" --seed "$SEED" --setting "$ST" --split test
      fi
    done
  done
done
echo "[$(ts)] SENSITIVITY RUN COMPLETE"
