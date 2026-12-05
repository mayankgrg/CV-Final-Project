"""
Dark-pixel control labels (task 1.7): does a "shadow" probe just find dark pixels?

    python dark_labels.py --images pass1/images --shadow pass1/labels/shadow --out pass1/labels

For each image (luminance Y = 0.299 R + 0.587 G + 0.114 B of the final image):
    dark/masks/<name>.png            the darkest pixels, same AREA as the image's shadow mask
                                     (at least MIN_FRAC of the image) -> area-matched control
    dark_nonshadow/masks/<name>.png  dark pixels that are NOT shadow (dark objects, tyres, hair ...)
    dark_stats.csv                   name, shadow_fraction, dark_fraction, dark_shadow_iou

dark_shadow_iou says how much "shadow" and "darkest pixels" coincide per image. If the shadow
probe beats the dark probe, or the two emerge at different steps, the probe is not just darkness.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

MIN_FRAC = 0.02


def dark_masks(img: Image.Image, shadow: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
    y = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    frac = max(float(shadow.mean()), MIN_FRAC)
    k = max(1, int(round(frac * y.size)))
    thresh = np.partition(y.ravel(), k - 1)[k - 1]       # k-th darkest value
    dark = y <= thresh
    return dark, dark & ~shadow


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", required=True)
    p.add_argument("--shadow", required=True, help="shadow_detect.py output folder (has masks/)")
    p.add_argument("--out", required=True, help="labels folder; dark/ and dark_nonshadow/ go inside")
    args = p.parse_args()

    out = Path(args.out)
    for sub in ("dark", "dark_nonshadow"):
        (out / sub / "masks").mkdir(parents=True, exist_ok=True)

    rows = []
    for f in sorted(Path(args.images).glob("*.png")):
        sp = Path(args.shadow) / "masks" / f.name
        if not sp.exists():
            continue
        shadow = np.asarray(Image.open(sp)) > 127
        dark, dark_ns = dark_masks(Image.open(f), shadow)
        Image.fromarray((dark * 255).astype(np.uint8)).save(out / "dark" / "masks" / f.name)
        Image.fromarray((dark_ns * 255).astype(np.uint8)).save(out / "dark_nonshadow" / "masks" / f.name)
        union = (dark | shadow).sum()
        iou = float((dark & shadow).sum() / union) if union else 0.0
        rows.append((f.stem, round(float(shadow.mean()), 5), round(float(dark.mean()), 5), round(iou, 4)))

    with (out / "dark_stats.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "shadow_fraction", "dark_fraction", "dark_shadow_iou"])
        w.writerows(rows)
    ious = np.array([r[3] for r in rows]) if rows else np.zeros(1)
    print(f"{len(rows)} images -> {out}/dark, {out}/dark_nonshadow | "
          f"dark-vs-shadow IoU median {np.median(ious):.2f} [25-75%: {np.percentile(ious, 25):.2f}-{np.percentile(ious, 75):.2f}]")


if __name__ == "__main__":
    main()
