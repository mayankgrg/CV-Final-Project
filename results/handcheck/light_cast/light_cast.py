"""Light-direction cast masks (idea 2): keep only the shadow the object throws, in the direction the light points.

Rule (cast_v4), starting from s = opening(shadow & ~object, 9x9) like the current masks:
  1. foot   = the lowest 20% of the object's pixels (where an object meets the ground).
  2. attach = shadow components of s touching the foot (gap <= max(6, 0.08*sqrt(A))).
              None -> no own cast shadow -> empty mask.
  3. light direction d = area-weighted mean direction from the foot centroid to the attached shadow pixels
     (the shadow points away from the light).
  4. drop attached pixels above the object's vertical middle (wall/background shade behind the object).
  5. cast   = attached pixels within a +-70 degree cone around d and closer than 3*sqrt(A) to the object
              (long shadows allowed, side/background shade dropped).
Usage: python light_cast.py <shadow mask dir> <object mask dir> <out dir> [stems file]
"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

OPEN = np.ones((9, 9), bool)


def load(p):
    return np.asarray(Image.open(p).convert("L")) > 127


def light_cast(sh, ob, cone_deg=70, max_len=3.0, foot_frac=0.2):
    A = ob.sum()
    z = np.zeros_like(ob)
    if A == 0:
        return z, {}
    r = np.sqrt(A)
    s = ndi.binary_opening(sh & ~ob, structure=OPEN)
    ys, xs = np.nonzero(ob)
    foot = ob & (np.arange(ob.shape[0])[:, None] >= np.quantile(ys, 1 - foot_frac))
    fy, fx = np.nonzero(foot)
    cy, cx = fy.mean(), fx.mean()
    lab, n = ndi.label(s, structure=np.ones((3, 3)))
    gap = max(6.0, 0.08 * r)
    near_foot = ndi.distance_transform_edt(~foot) <= gap
    ids = np.unique(lab[near_foot & s]); ids = ids[ids > 0]
    if len(ids) == 0:
        return z, dict(attached=0)
    att = np.isin(lab, ids)
    dist_obj = ndi.distance_transform_edt(~ob)
    att &= dist_obj <= max_len * r
    att &= (np.arange(ob.shape[0])[:, None] >= ys.mean())   # ground shadows sit below the object's middle (drops wall shade above)
    py, px = np.nonzero(att)
    v = np.stack([py - cy, px - cx], 1)
    norm = np.linalg.norm(v, axis=1) + 1e-6
    d = (v / norm[:, None]).sum(0)
    if np.linalg.norm(d) < 1e-6:
        return att, dict(attached=len(ids))
    d /= np.linalg.norm(d)
    cos = (v @ d) / norm
    keep = cos >= np.cos(np.deg2rad(cone_deg))
    cast = np.zeros_like(ob)
    cast[py[keep], px[keep]] = True
    return cast, dict(attached=len(ids), dir_deg=float(np.degrees(np.arctan2(-d[0], d[1]))))


if __name__ == "__main__":
    shd, obd, out = map(Path, sys.argv[1:4])
    out.mkdir(parents=True, exist_ok=True)
    stems = Path(sys.argv[4]).read_text().split() if len(sys.argv) > 4 else [p.stem for p in sorted(shd.glob("*.png"))]
    for s in stems:
        cast, st = light_cast(load(shd / f"{s}.png"), load(obd / f"{s}.png"))
        Image.fromarray((cast * 255).astype(np.uint8)).save(out / f"{s}.png")
    print(f"{len(stems)} masks -> {out}")
