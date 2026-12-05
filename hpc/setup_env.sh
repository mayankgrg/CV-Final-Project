#!/bin/bash
# One-time setup on NYU HPC Cloud Bursting: Singularity overlay + conda env + model download.
#
# Run it INSIDE an interactive GPU session (so we can check CUDA works):
#   srun --account=csci_ga_2271-2026fa --partition=g2-standard-12 --gres=gpu:1 --time=01:00:00 --pty /bin/bash
#   ls /share/apps/images | grep -i cuda          # pick a CUDA 12.x Ubuntu image
#   SIF=/share/apps/images/<that-image>.sif bash hpc/setup_env.sh
#
# Safe to re-run: finished parts are skipped.
set -euo pipefail

BASE=/scratch/$USER/cv_project
OVERLAY_NAME=overlay-15GB-500K.ext3
OVERLAY=$BASE/$OVERLAY_NAME
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}

SING=$(command -v singularity || command -v apptainer || true)
[ -n "$SING" ] || { echo "singularity/apptainer not found on this node"; exit 1; }

if [ -z "${SIF:-}" ]; then
  echo "Set SIF to a CUDA image. Candidates:"
  ls /share/apps/images | grep -i cuda || ls /share/apps/images
  echo "Then: SIF=/share/apps/images/<file>.sif bash hpc/setup_env.sh"
  exit 1
fi

mkdir -p "$BASE"/{logs,hf_cache,outputs}
echo "$SIF" > "$BASE/sif_path"          # the batch script reads this

# 1. overlay file (a 15 GB filesystem-in-a-file that holds conda; avoids /scratch file-count limits)
if [ ! -f "$OVERLAY" ]; then
  if [ ! -f "/share/apps/overlay-fs-ext3/$OVERLAY_NAME.gz" ]; then
    echo "$OVERLAY_NAME.gz not found. Available templates:"; ls /share/apps/overlay-fs-ext3; exit 1
  fi
  echo "Copying overlay template ..."
  cp -p "/share/apps/overlay-fs-ext3/$OVERLAY_NAME.gz" "$BASE/"
  gunzip "$OVERLAY.gz"
fi

# 2. conda + packages inside the overlay, 3. model download into /scratch
"$SING" exec --nv --overlay "$OVERLAY:rw" "$SIF" /bin/bash -c "
set -e
if [ ! -d /ext3/miniforge3 ]; then
  echo 'Installing Miniforge ...'
  wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/miniforge.sh
  bash /tmp/miniforge.sh -b -p /ext3/miniforge3
  rm /tmp/miniforge.sh
fi

cat > /ext3/env.sh <<'EOF'
#!/bin/bash
unset -f which
source /ext3/miniforge3/etc/profile.d/conda.sh
export PATH=/ext3/miniforge3/bin:\$PATH
EOF
source /ext3/env.sh

echo 'Installing Python packages ...'
pip install -q --upgrade pip
pip install -q torch --index-url $TORCH_INDEX
pip install -q diffusers transformers accelerate safetensors scipy pillow numpy

python - <<'EOF'
import torch
print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
else:
    print('!! CUDA not available. Check nvidia-smi; you may need a different TORCH_INDEX (e.g. .../whl/cu124 or cu128).')
EOF

echo 'Downloading Stable Diffusion v1.4 (~4 GB) to $BASE/hf_cache ...'
HF_HOME=$BASE/hf_cache python -c \"from huggingface_hub import snapshot_download; snapshot_download('CompVis/stable-diffusion-v1-4', allow_patterns=['*.json','*.txt','unet/*.safetensors','vae/*.safetensors','text_encoder/*.safetensors','tokenizer/*'])\"
"

echo
echo "Setup done. Base folder: $BASE"
echo "Next: run a quick test (see HPC.md, step 5), then sbatch hpc/generate.sbatch"
