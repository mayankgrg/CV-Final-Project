#!/bin/bash
# Label a generated run on this machine (Mac or any GPU box): SILT shadow + TRACER object
# + cast-shadow score + keep list. Safe to rerun: finished masks are reused.
#
#   ./label_run.sh pass1            # reads pass1/images, writes pass1/labels + pass1/keep.txt
#   MAX_KEEP=1000 ./label_run.sh pass1
set -euo pipefail

RUN=${1:?usage: ./label_run.sh <run dir with images/>}
MAX_KEEP=${MAX_KEEP:-1000}
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}

echo "[$(date +%T)] SILT shadow masks"
$PY -u shadow_detect.py --ckpt weights/silt_pvt_b5_sbu.pth --images "$RUN/images" --out "$RUN/labels/shadow"
echo "[$(date +%T)] TRACER object masks"
$PY -u object_detect.py --ckpt weights/tracer_te7.pth --images "$RUN/images" --out "$RUN/labels/object"
echo "[$(date +%T)] cast-shadow score + keep list"
$PY -u shadow_score.py --shadow "$RUN/labels/shadow" --object "$RUN/labels/object" \
    --out "$RUN/labels/cast_scores.csv" --save-cast "$RUN/labels/cast" \
    --keep-out "$RUN/keep.txt" --max-keep "$MAX_KEEP"
echo "[$(date +%T)] done"
