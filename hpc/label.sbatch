#!/bin/bash
#SBATCH --job-name=label
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/%u/cv_project/logs/%x-%j.out
#
# Label a generated run: SILT shadow masks + TRACER object masks + cast-shadow score + keep list.
#
#   sbatch hpc/label.sbatch /scratch/$USER/cv_project/pass1
#
# Reads  <run>/images/*.png
# Writes <run>/labels/shadow, <run>/labels/object, <run>/labels/cast,
#        <run>/labels/cast_scores.csv and <run>/keep.txt (stems for generate.py --only-stems)
# Needs in $CODE: shadow_detect.py object_detect.py shadow_score.py third_party/SILT third_party/TRACER
#                 weights/silt_pvt_b5_sbu.pth weights/tracer_te7.pth
set -euo pipefail

RUN=${1:?usage: sbatch hpc/label.sbatch <run dir with images/>}
BASE=/scratch/$USER/cv_project
CODE=$BASE/code

echo "job $SLURM_JOB_ID on $(hostname) | run=$RUN"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
source "$BASE/env.sh"
cd "$CODE"

python -u shadow_detect.py --ckpt weights/silt_pvt_b5_sbu.pth --images "$RUN/images" --out "$RUN/labels/shadow"
python -u object_detect.py --ckpt weights/tracer_te7.pth      --images "$RUN/images" --out "$RUN/labels/object"
python -u shadow_score.py --shadow "$RUN/labels/shadow" --object "$RUN/labels/object" \
    --out "$RUN/labels/cast_scores.csv" --save-cast "$RUN/labels/cast" --keep-out "$RUN/keep.txt"
echo "done"
