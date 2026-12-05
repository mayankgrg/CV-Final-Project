#!/bin/bash
#SBATCH --job-name=sd-gen
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/%u/cv_project/logs/%x-%j.out
#
# Generate images (+ optional activations) with Stable Diffusion on one GPU.
# Everything after the script name is passed to generate.py, e.g.
#
#   sbatch hpc/generate.sbatch --prompts-file prompts.txt --seeds 0 1 2
#   sbatch hpc/generate.sbatch --prompts-file prompts.txt --save-activations --act-pool 16 --act-steps 0 2 4 14
#
# Output goes to /scratch/$USER/cv_project/outputs unless you pass --out-dir.
# If the job is preempted/requeued, it resumes and skips finished images.
#
# Partition: A100 (the L4 partition g2-standard-12 is rejected for this account).
set -euo pipefail

BASE=/scratch/$USER/cv_project
CODE=$BASE/code

echo "job $SLURM_JOB_ID on $(hostname) | restart count: ${SLURM_RESTART_COUNT:-0}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

cd "$CODE"
export HF_HUB_OFFLINE=1            # model was downloaded during setup

if [ -f "$BASE/env.sh" ]; then
  # setup_env_direct.sh (Miniforge in /scratch, no container)
  source "$BASE/env.sh"
  exec python -u generate.py --out-dir "$BASE/outputs" "$@"
else
  # setup_env.sh (Singularity overlay)
  SIF=$(cat "$BASE/sif_path")
  SING=$(command -v singularity || command -v apptainer)
  "$SING" exec --nv --overlay "$BASE/overlay-15GB-500K.ext3:ro" "$SIF" /bin/bash -c '
    source /ext3/env.sh
    export HF_HOME='"$BASE"'/hf_cache
    exec python -u generate.py --out-dir '"$BASE"'/outputs "$@"
  ' _ "$@"
fi
