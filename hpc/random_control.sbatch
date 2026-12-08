#!/bin/bash
#SBATCH --job-name=randctl
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/%u/cv_project/logs/%x-%j.out
#
# Random-weights control (task 3.1):
#   1. random-init U-Net, same inputs as pass 2  -> $BASE/pass2_random/activations  (~84 GB, temporary)
#   2. same probes as the main sweep             -> $BASE/results/probes_random.csv
#   3. delete the temporary activations once the CSV is complete
# Both steps resume if the job is cut off: just resubmit.
#
#   sbatch hpc/random_control.sbatch
#   LABELS=$BASE/pass1/labels_v2 TAG=_v3 sbatch hpc/random_control.sbatch   # fixed shadow labels -> probes_random_v3.csv
# Use a new TAG for new labels: probe.py skips layers already in its output CSV.
set -euo pipefail

BASE=/scratch/$USER/cv_project
L=${LABELS:-$BASE/pass1/labels}
TAG=${TAG:-}
OUT=$BASE/pass2_random
CSV=$BASE/results/probes_random$TAG.csv
echo "job $SLURM_JOB_ID on $(hostname) | restart count: ${SLURM_RESTART_COUNT:-0} | labels: $L | out: $CSV"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
source "$BASE/env.sh"
export HF_HUB_OFFLINE=1
cd "$BASE/code"

python -u random_control.py --run "$BASE/pass2" --out "$OUT" --weights random --chunk 5
python -u probe.py --acts "$OUT/activations" \
    --label shadow="$L/shadow" cast="$L/cast" object="$L/object" dark="$L/dark" dark_ns="$L/dark_nonshadow" \
    --out "$CSV"

ROWS=$(($(wc -l < "$CSV") - 1))
if [ "$ROWS" -eq 1275 ]; then
  echo "probes complete ($ROWS rows) -> deleting temporary activations in $OUT"
  rm -rf "$OUT/activations"
else
  echo "WARNING: $CSV has $ROWS rows (expected 1275) - keeping $OUT for a resubmit"
fi
echo "done"
