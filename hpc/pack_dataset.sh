#!/bin/bash
# Pack the 1000-image generated dataset (images + masks, no activations) for download.
# Run on the HPC:  bash code/hpc/pack_dataset.sh   (needs code/make_prompt_list.py)
# Mask layout: cast/<stem>.png, the others <label>/masks/<stem>.png
# Output: /scratch/$USER/cv_project/dataset_1000.tar.gz  (~0.5 GB)
set -euo pipefail
cd /scratch/$USER/cv_project

LIST=$(mktemp)
while read -r s; do
  [ -z "$s" ] && continue
  ls -d pass1/images/"$s".* pass1/labels_v2/cast/"$s".* pass1/labels_v2/{shadow,object,dark,dark_nonshadow}/masks/"$s".* 2>/dev/null || true
done < pass1/keep.txt > "$LIST"

echo "files listed: $(wc -l < "$LIST") (expect about 6000 = 1000 images x 6)"
python3 code/make_prompt_list.py pass1/keep.txt code/prompts_v2_all_meta.csv dataset_prompts.csv
EXTRA="pass1/keep.txt code/prompts_v2_all_meta.csv dataset_prompts.csv"
[ -f results/probes_v3_split.txt ] && EXTRA="$EXTRA results/probes_v3_split.txt"

# -h follows the labels_v2/object symlink so the real masks go in the archive
tar -czhf dataset_1000.tar.gz -T "$LIST" $EXTRA
rm -f "$LIST"
ls -lh dataset_1000.tar.gz
