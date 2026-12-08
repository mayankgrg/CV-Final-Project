"""
Hand-check sheets for the pseudo-labels (task 1.8).

    python contact_sheet.py --run pass1 --keep pass1/keep.txt --n 50 --out results/handcheck

Picks --n random images from the kept list (fixed seed) and draws one numbered row per image:
    image | shadow mask (SILT, blue) | cast shadow (yellow) + object (orange)
Masks are drawn as a light fill plus outline so the image underneath stays visible.
Writes  sheet_01.png ... (10 rows per page), sheets.pdf (all pages), and ratings.csv to fill in:
    id, stem, shadow, cast, object, notes      with  g = good, p = partial, w = wrong
Then  python contact_sheet.py --summarize results/handcheck/ratings.csv  prints label accuracy.
CPU only, a few seconds.
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

COLOR = {"shadow": (37, 125, 224), "cast": (242, 166, 0), "object": (244, 114, 48)}
PANEL, PAD, HEAD = 300, 8, 30


def find(d: Path, stem: str) -> Path:
    for p in (d / "masks" / f"{stem}.png", d / f"{stem}.png"):
        if p.exists():
            return p
    raise FileNotFoundError(f"{stem}.png not in {d}")


def mask(d: Path, stem: str) -> np.ndarray:
    m = Image.open(find(d, stem)).convert("L").resize((PANEL, PANEL), Image.NEAREST)
    return np.asarray(m) >= 128


def overlay(img: np.ndarray, masks: list[tuple[np.ndarray, tuple]]) -> Image.Image:
    out = img.astype(np.float32)
    for m, col in masks:
        out[m] = 0.55 * out[m] + 0.45 * np.array(col)                       # light fill
    for m, col in masks:
        mi = Image.fromarray((m * 255).astype(np.uint8))
        edge = (np.asarray(mi.filter(ImageFilter.MaxFilter(3))) > 0) & ~(np.asarray(mi.filter(ImageFilter.MinFilter(3))) > 0)
        out[edge] = col                                                     # outline
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def build(args):
    run = Path(args.run)
    stems = [s for s in Path(args.keep).read_text().split() if s]
    rng = random.Random(args.seed)
    pick = sorted(rng.sample(stems, min(args.n, len(stems))))
    lab = {k: run / "labels" / k for k in ("shadow", "cast", "object")}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    f_big, f_small = font(18), font(14)
    pages = []
    per = args.per_page
    for pg in range(0, len(pick), per):
        chunk = pick[pg:pg + per]
        W = 3 * PANEL + 4 * PAD + 60
        H = HEAD + len(chunk) * (PANEL + PAD) + PAD
        sheet = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(sheet)
        for c, t in enumerate(["image", "shadow (SILT)", "cast shadow (yellow) + object (orange)"]):
            d.text((60 + PAD + c * (PANEL + PAD), 6), t, fill=(25, 25, 25), font=f_small)
        for r, stem in enumerate(chunk):
            i = pg + r + 1
            y = HEAD + r * (PANEL + PAD)
            img = np.asarray(Image.open(run / "images" / f"{stem}.png").convert("RGB").resize((PANEL, PANEL)))
            panels = [Image.fromarray(img),
                      overlay(img, [(mask(lab["shadow"], stem), COLOR["shadow"])]),
                      overlay(img, [(mask(lab["object"], stem), COLOR["object"]),
                                    (mask(lab["cast"], stem), COLOR["cast"])])]
            for c, pnl in enumerate(panels):
                sheet.paste(pnl, (60 + PAD + c * (PANEL + PAD), y))
            d.text((8, y + PANEL // 2 - 12), f"{i:2d}", fill=(25, 25, 25), font=f_big)
            d.text((8, y + PANEL // 2 + 10), stem.split("_")[0], fill=(102, 102, 102), font=font(10))
        name = out / f"sheet_{pg // per + 1:02d}.png"
        sheet.save(name)
        pages.append(sheet)
        print(f"{name}  (images {pg + 1}-{pg + len(chunk)})")
    pages[0].save(out / "sheets.pdf", save_all=True, append_images=pages[1:], resolution=100)

    rp = out / "ratings.csv"
    if rp.exists():
        print(f"{rp} exists, not overwritten")
    else:
        with rp.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "stem", "shadow", "cast", "object", "notes"])
            for i, s in enumerate(pick, 1):
                w.writerow([i, s, "", "", "", ""])
    print(f"{len(pick)} images -> {out}/sheets.pdf ; fill in {rp} with g / p / w")


def summarize(path):
    rows = list(csv.DictReader(open(path)))
    print(f"{len(rows)} rated images")
    for k in ("shadow", "cast", "object"):
        c = Counter(r[k].strip().lower()[:1] for r in rows if r[k].strip())
        n = sum(c.values())
        if not n:
            continue
        print(f"  {k:7s} good {c['g']:3d} ({c['g'] / n:4.0%})  partial {c['p']:3d} ({c['p'] / n:4.0%})  "
              f"wrong {c['w']:3d} ({c['w'] / n:4.0%})   usable (good+partial) {(c['g'] + c['p']) / n:4.0%}  n={n}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", help="run folder with images/ and labels/{shadow,cast,object}")
    p.add_argument("--keep", help="kept stems (keep.txt)")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--per-page", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/handcheck")
    p.add_argument("--summarize", metavar="RATINGS_CSV", help="print accuracy from a filled ratings.csv")
    args = p.parse_args()
    if args.summarize:
        summarize(args.summarize)
    else:
        if not (args.run and args.keep):
            p.error("--run and --keep are required (or use --summarize)")
        build(args)


if __name__ == "__main__":
    main()
