#!/bin/bash
# One-time setup WITHOUT Singularity: Miniforge + packages + model, all inside /scratch.
# Use this when `singularity` is not available (e.g. inside an OOD Code Server terminal).
#
#   cd /scratch/$USER/cv_project/code
#   bash hpc/setup_env_direct.sh
#
# Safe to re-run: finished parts are skipped.
set -euo pipefail

BASE=/scratch/$USER/cv_project
CONDA=$BASE/miniforge3
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}
export PIP_CACHE_DIR=$BASE/.pip_cache          # keep caches off the small home quota
export HF_HOME=$BASE/hf_cache

mkdir -p "$BASE"/{logs,hf_cache,outputs}

# 1. Miniforge (a small conda) in /scratch
if [ ! -x "$CONDA/bin/python" ]; then
  echo "Installing Miniforge into $CONDA ..."
  URL=https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  if command -v wget >/dev/null; then wget -q "$URL" -O "$BASE/miniforge.sh"; else curl -fsSL "$URL" -o "$BASE/miniforge.sh"; fi
  bash "$BASE/miniforge.sh" -b -p "$CONDA"
  rm "$BASE/miniforge.sh"
fi

# 2. env.sh: `source` this to get the right python (batch script does it too)
cat > "$BASE/env.sh" <<EOF
export PATH=$CONDA/bin:\$PATH
export HF_HOME=$BASE/hf_cache
export PIP_CACHE_DIR=$BASE/.pip_cache
EOF
source "$BASE/env.sh"
echo "python: $(which python) ($(python --version))"

# 3. packages
echo "Installing Python packages ..."
pip install -q --upgrade pip
pip install -q torch --index-url "$TORCH_INDEX"
pip install -q diffusers transformers accelerate safetensors scipy pillow numpy ipykernel

python - <<'EOF'
import torch
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("(no GPU on this node - expected on a CPU session)")
EOF

# 4. model weights (~4 GB) into /scratch
echo "Downloading Stable Diffusion v1.4 to $HF_HOME ..."
python -c "
from huggingface_hub import snapshot_download
snapshot_download('CompVis/stable-diffusion-v1-4', allow_patterns=[
    '*.json', '*.txt', 'unet/*.safetensors', 'vae/*.safetensors',
    'text_encoder/*.safetensors', 'tokenizer/*'])
"

echo
echo "Setup done. Base folder: $BASE"
echo "Activate in any terminal with:  source $BASE/env.sh"
