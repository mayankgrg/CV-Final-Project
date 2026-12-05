#!/bin/bash
# Fetch the two detectors used for labels and their weights (not stored in git).
#   SILT  (shadow masks, ICCV 2023)      github.com/Cralence/SILT
#   TRACER (object masks, AAAI 2022)     github.com/Karel911/TRACER
# Run from the project folder:  ./setup_third_party.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p third_party weights

[ -d third_party/SILT ]   || git clone -q --depth 1 https://github.com/Cralence/SILT.git third_party/SILT
[ -d third_party/TRACER ] || git clone -q --depth 1 https://github.com/Karel911/TRACER.git third_party/TRACER

# TRACER hard-codes .cuda() in one place; make it follow the input's device (CPU / MPS / CUDA)
sed -i.bak 's/mask = self.mask_radial(img=x, r=self.radius).cuda()/mask = self.mask_radial(img=x, r=self.radius).to(x.device)/' \
    third_party/TRACER/modules/att_modules.py && rm -f third_party/TRACER/modules/att_modules.py.bak

# weights: TRACER TE-7 (GitHub release, 267 MB), SILT PVT-v2-B5 trained on SBU (Google Drive, 345 MB; needs `pip install gdown`)
[ -f weights/tracer_te7.pth ] || curl -L -o weights/tracer_te7.pth \
    https://github.com/Karel911/TRACER/releases/download/v1.0/TRACER-Efficient-7.pth
[ -f weights/silt_pvt_b5_sbu.pth ] || gdown 1CvO6xoXdUw72xGFyhHfroi4LjGyEjBKD -O weights/silt_pvt_b5_sbu.pth
echo "third_party/ and weights/ ready"
