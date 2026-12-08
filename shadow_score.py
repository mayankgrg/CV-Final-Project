"""
Cast-shadow score per image, from SILT shadow masks + TRACER object masks.

    python shadow_score.py --shadow labels/shadow --object labels/object --out labels/cast_scores.csv \
        [--save-cast labels/cast]

Score idea: raw SILT shadow % also counts dark objects, tile gaps and building shade. We keep only
shadow that is (1) outside the object, (2) not a thin line (morphological opening), and (3) within a
band around the object whose width scales with object size. Score = that area / object area.
On the 160 hand-rated pilot images this separates "clear shadow" from weak/none with AUC 0.74
(raw shadow % gives 0.58). Default filter (score >= 0.10, object 1-45% of image) keeps 91/160,
clear rate 39% -> 62%, keeps 56/63 clear images, no-shadow images 25% -> 9%.

CSV columns: name, object_fraction, shadow_fraction, cast_score
--save-cast writes the near-object shadow mask (255 = cast shadow) per image.
--save-shadow writes the shadow mask with the object's own pixels removed. SILT marks dark object
materials (black scooter, brown horse, wooden crate) as shadow: a median 25% of each raw mask lies on
the object (results/handcheck/diagnosis). shadow_fraction in the CSV is then also measured off-object.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

OPEN_PX = 9        # removes shadow structures thinner than ~9 px (grout, cracks, plank gaps)
BAND = 0.5         # band half-width = BAND * sqrt(object area) pixels


def cast_shadow(shadow: np.ndarray, obj: np.ndarray) -> tuple[np.ndarray, float]:
    """Returns (near-object shadow mask, score = its area / object area)."""
    a = int(obj.sum())
    if a == 0:
        return np.zeros_like(shadow), 0.0
    s = ndi.binary_opening(shadow & ~obj, structure=np.ones((OPEN_PX, OPEN_PX)))
    near = s & (ndi.distance_transform_edt(~obj) <= BAND * np.sqrt(a))
    return near, float(near.sum() / a)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shadow", required=True, help="shadow_detect.py output folder (has masks/)")
    p.add_argument("--object", required=True, help="object_detect.py output folder (has masks/)")
    p.add_argument("--out", required=True, help="CSV path")
    p.add_argument("--save-cast", default=None, help="folder for cast-shadow masks")
    p.add_argument("--save-shadow", default=None,
                   help="folder for shadow masks with object pixels removed (written to <dir>/masks)")
    p.add_argument("--keep-out", default=None, help="write stems that pass the filter (for generate.py --only-stems)")
    p.add_argument("--min-score", type=float, default=0.10)
    p.add_argument("--max-keep", type=int, default=None,
                   help="keep at most N images, highest cast_score first (caps pass-2 disk use)")
    p.add_argument("--obj-range", type=float, nargs=2, default=(0.01, 0.45),
                   help="allowed object fraction (drops missing objects and close-ups)")
    args = p.parse_args()

    if args.save_cast:
        Path(args.save_cast).mkdir(parents=True, exist_ok=True)
    if args.save_shadow:
        (Path(args.save_shadow) / "masks").mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted((Path(args.shadow) / "masks").glob("*.png")):
        if f.name.endswith(".tmp.png"):          # leftover from an interrupted run
            continue
        of = Path(args.object) / "masks" / f.name
        if not of.exists():
            continue
        sh = np.asarray(Image.open(f)) > 127
        ob = np.asarray(Image.open(of)) > 127
        if args.save_shadow:
            sh = sh & ~ob
            Image.fromarray((sh * 255).astype(np.uint8)).save(Path(args.save_shadow) / "masks" / f.name)
        near, score = cast_shadow(sh, ob)
        if args.save_cast:
            Image.fromarray((near * 255).astype(np.uint8)).save(Path(args.save_cast) / f.name)
        rows.append((f.stem, round(float(ob.mean()), 5), round(float(sh.mean()), 5), round(score, 5)))

    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "object_fraction", "shadow_fraction", "cast_score"])
        w.writerows(rows)
    print(f"{len(rows)} images -> {args.out}")

    if args.keep_out:
        lo, hi = args.obj_range
        passed = [(sc, n) for n, of, _, sc in rows if sc >= args.min_score and lo <= of <= hi]
        if args.max_keep is not None:
            passed = sorted(passed, reverse=True)[:args.max_keep]
        keep = sorted(n for _, n in passed)
        Path(args.keep_out).write_text("\n".join(keep) + "\n")
        print(f"kept {len(keep)}/{len(rows)} (cast_score >= {args.min_score}, {lo} <= object <= {hi}"
              f"{', top ' + str(args.max_keep) if args.max_keep else ''}) -> {args.keep_out}")


if __name__ == "__main__":
    main()
