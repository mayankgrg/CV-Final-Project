#!/bin/bash
#SBATCH --job-name=relabel
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/%u/cv_project/logs/%x-%j.out
#
# Shadow-label fix (task 1.11). Same images and activations, new labels in pass1/labels_v2:
#   1. SILT whole-image only (--no-crop): drops the crop-pass fragments
#   2. object pixels removed from the shadow mask (--save-shadow); cast recomputed from it
#   3. dark / dark_nonshadow controls recomputed against the new shadow masks
# Old labels in pass1/labels and keep.txt are not touched (no --keep-out: the 1000 images stay the same).
#
#   sbatch hpc/relabel.sbatch
#   then: CAST_DIR=$BASE/pass1/labels_v2/cast TAG=_v3 sbatch hpc/probe.sbatch --per-image $BASE/results/per_image_v3
set -euo pipefail

BASE=/scratch/$USER/cv_project
RUN=$BASE/pass1
OUT=$RUN/labels_v2
echo "job $SLURM_JOB_ID on $(hostname) | restart count: ${SLURM_RESTART_COUNT:-0}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
source "$BASE/env.sh"
cd "$BASE/code"
mkdir -p "$OUT"

echo "[$(date +%T)] SILT, whole image only"
python -u shadow_detect.py --ckpt weights/silt_pvt_b5_sbu.pth --images "$RUN/images" --out "$OUT/shadow_raw" --no-crop
echo "[$(date +%T)] remove object pixels + cast masks"
python -u shadow_score.py --shadow "$OUT/shadow_raw" --object "$RUN/labels/object" \
    --out "$OUT/cast_scores.csv" --save-cast "$OUT/cast" --save-shadow "$OUT/shadow"
echo "[$(date +%T)] dark controls"
python -u dark_labels.py --images "$RUN/images" --shadow "$OUT/shadow" --out "$OUT"
ln -sfn "$RUN/labels/object" "$OUT/object"          # object masks are unchanged
echo "[$(date +%T)] done -> $OUT"
