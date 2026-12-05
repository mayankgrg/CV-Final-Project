"""
Check that images with the same name in two folders are identical
(e.g. pass-2 re-generation vs the pass-1 image the labels were made from).

    python compare_images.py /scratch/$USER/cv_project/pass1/images /scratch/$USER/cv_project/pass2/images
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

a_dir, b_dir = map(Path, sys.argv[1:3])
names = sorted(p.name for p in b_dir.glob("*.png") if (a_dir / p.name).exists())
if not names:
    sys.exit("no images with matching names")

worst, n_identical = 0, 0
for n in names:
    a = np.asarray(Image.open(a_dir / n), dtype=np.int16)
    b = np.asarray(Image.open(b_dir / n), dtype=np.int16)
    d = int(np.abs(a - b).max())
    worst = max(worst, d)
    n_identical += d == 0
print(f"{len(names)} pairs | identical: {n_identical} | largest pixel difference: {worst} (0-255 scale)")
print("OK" if worst <= 2 else "WARNING: images differ; labels from pass 1 may not match pass-2 activations")
