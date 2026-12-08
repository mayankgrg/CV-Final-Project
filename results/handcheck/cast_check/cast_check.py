"""Cast-mask check: measure spill / clipping on local images and build blinded A/B panels.

Sets: 40 pilot v2f images (SILT probs cached in scratch silt/*.npz, objects in labels/obj_pilot_v2f)
      24 mini images (labels_v2 shadow = global-only & ~object, objects in mini/labels/object).
Variants of the cast mask (all start from s = opening(shadow & ~object, 9x9)):
  old      : SILT with crop pass, band 0.5*sqrt(A)          (what the paper's first labels used)
  cur      : SILT global only, band 0.5*sqrt(A)             (labels_v2 = current)
  touch    : cur, keeping only components of s that touch the object (gap <= G)
  touch_ext: components of s that touch the object, clipped at 1.5*sqrt(A) (lets long shadows through)
"""
import csv, json, random, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

P = Path("/Users/mayankgarg/Downloads/Computer Vision/Project")
S = Path("/private/tmp/claude-501/s/041342516271/scratchpad")
OUT = S / "castcheck"
OPEN = np.ones((9, 9), bool)


def load(path):
    return np.asarray(Image.open(path).convert("L")) > 127


def items():
    for f in sorted((S / "silt").glob("*.npz")):
        d = np.load(f)
        ob = load(P / "labels/obj_pilot_v2f/masks" / f"{f.stem}.png")
        yield f.stem, P / "images/pilot_v2f/images" / f"{f.stem}.png", ob, d["glob"] > 0.7, d["tta"] > 0.7
    for f in sorted((S / "mini/labels_v2/shadow/masks").glob("*.png")):
        ob = load(S / "mini/labels/object/masks" / f.name)
        old = load(S / "mini/labels/shadow/masks" / f.name)
        yield "m_" + f.stem, S / "mini/images" / f.name, ob, load(f), old


def variants(sh, ob):
    A = ob.sum()
    if A == 0:
        z = np.zeros_like(ob); return dict(cur=z, touch=z, touch_ext=z), {}
    r = np.sqrt(A)
    s = ndi.binary_opening(sh & ~ob, structure=OPEN)
    dist = ndi.distance_transform_edt(~ob)
    band = dist <= 0.5 * r
    cur = s & band
    lab, n = ndi.label(s, structure=np.ones((3, 3)))
    gap = max(6.0, 0.05 * r)
    touching = np.unique(lab[(dist <= gap) & s])
    touching = touching[touching > 0]
    tmask = np.isin(lab, touching)
    touch = cur & tmask
    touch_ext = tmask & (dist <= 1.5 * r)
    stats = dict(
        spill=float((cur & ~tmask).sum() / max(cur.sum(), 1)),          # share of cast mask not connected to object
        clip=float((tmask & ~band).sum() / max(tmask.sum(), 1)),         # share of touching shadow cut off by the band
        cur_area=float(cur.sum() / A), ext_area=float(touch_ext.sum() / A))
    return dict(cur=cur, touch=touch, touch_ext=touch_ext), stats


def overlay(img, mask, ob):
    g = np.asarray(img.convert("L").resize(mask.shape[::-1]), np.float32)[..., None].repeat(3, 2) * 0.55 + 60
    g[ob] = g[ob] * 0.6 + np.array([230, 110, 50]) * 0.4
    g[mask] = g[mask] * 0.3 + np.array([240, 180, 0]) * 0.7
    return Image.fromarray(np.clip(g, 0, 255).astype(np.uint8))


def main():
    rows, panels = [], []
    rng = random.Random(0)
    key = {}
    for stem, ip, ob, sh_new, sh_old in items():
        v, st = variants(sh_new, ob)
        vo, _ = variants(sh_old, ob)
        st["old_area"] = float(vo["cur"].sum() / max(ob.sum(), 1))
        st["stem"] = stem
        rows.append(st)
        img = Image.open(ip).convert("RGB")
        pair = [("cur", v["cur"]), ("touch_ext", v["touch_ext"])]
        rng.shuffle(pair)
        key[stem] = [p[0] for p in pair]
        panels.append((stem, img, [overlay(img, m, ob) for _, m in pair]))
    with open(OUT / "stats.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["stem","spill","clip","cur_area","old_area","ext_area"], restval=""); w.writeheader(); w.writerows(rows)
    (OUT / "key.json").write_text(json.dumps(key))      # A/B mapping, read only after rating
    # pages of 8 rows: image | A | B
    t = 256
    for p in range(0, len(panels), 8):
        chunk = panels[p:p + 8]
        page = Image.new("RGB", (3 * t + 40, len(chunk) * (t + 18)), "white")
        from PIL import ImageDraw
        dr = ImageDraw.Draw(page)
        for i, (stem, img, ab) in enumerate(chunk):
            y = i * (t + 18)
            dr.text((2, y + 2), f"{p + i + 1}. {stem}", fill="black")
            for j, im in enumerate([img] + ab):
                page.paste(im.resize((t, t)), (j * (t + 20), y + 16))
            dr.text((t + 20 + 2, y + 2 + 0), "", fill="black")
        page.save(OUT / f"ab_{p // 8 + 1}.png")
    print(len(panels), "images; pages:", (len(panels) + 7) // 8)


if __name__ == "__main__":
    main()
