"""Which mask properties predict per-image probe AP (shadow, dec3_l2, test set)? Spearman correlations.
Needs the unpacked test masks (results/test_masks_v3.tar.gz) at ROOT."""
import csv, gzip, sys, numpy as np
from PIL import Image
from scipy import ndimage
from scipy.stats import spearmanr
ROOT = sys.argv[1] if len(sys.argv) > 1 else "/private/tmp/claude-501/s/041342516271/scratchpad/testmasks/pass1/"
ap = {}
for r in csv.DictReader(gzip.open("results/per_image_v3/dec3_l2.csv.gz", "rt")):
    if r["label"] == "shadow" and r["ap"] not in ("", "nan"):
        ap[(int(r["step"]), r["stem"])] = float(r["ap"])
stems = sorted({s for _, s in ap}); F = {}
for s in stems:
    m = np.asarray(Image.open(ROOT + f"labels_v2/shadow/masks/{s}.png").convert("L").resize((128, 128), Image.BOX)) >= 128
    lab, n = ndimage.label(m); sizes = np.bincount(lab.ravel())[1:] if n else np.array([0])
    F[s] = dict(share=m.mean(), ncomp=n, largest=sizes.max() / max(m.sum(), 1),
                thin=(m.sum() - ndimage.binary_erosion(m, iterations=2).sum()) / max(m.sum(), 1))
for st in (0, 14):
    a = np.array([ap[(st, s)] for s in stems])
    for k in F[stems[0]]:
        rho, p = spearmanr([F[s][k] for s in stems], a); print(f"step {st} AP vs {k:8s} rho={rho:+.2f} p={p:.1g}")
