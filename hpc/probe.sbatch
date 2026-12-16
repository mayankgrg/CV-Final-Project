#!/bin/bash
#SBATCH --job-name=probe
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/%u/cv_project/logs/%x-%j.out
#
# Full probe sweep: 16 self-attention layers + noisy latent, x 15 steps, x 5 labels.
#
#   sbatch hpc/probe.sbatch                       # -> $BASE/results/probes_guided.csv
#   sbatch hpc/probe.sbatch --epochs 50           # extra args go to probe.py
#
# Needs: pass2/activations (pass 2) and pass1/labels_v2 plus the guided labels in the checkout
# (label.sbatch + dark_labels.py). If the job hits its time limit, resubmit: finished layers are skipped.
set -euo pipefail

BASE=/scratch/$USER/cv_project
echo "job $SLURM_JOB_ID on $(hostname) | restart count: ${SLURM_RESTART_COUNT:-0}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
source "$BASE/env.sh"
cd "$BASE/code"
source hpc/probe_labels.sh

exec python -u probe.py --acts "$BASE/pass2/activations" \
    --label "${PROBE_LABELS[@]}" \
    --out "$BASE/results/probes$TAG.csv" --save-probes "$BASE/results/probes${TAG}_weights.pt" "$@"
