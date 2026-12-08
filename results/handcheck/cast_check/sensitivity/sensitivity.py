"""Timing sensitivity: re-run the prompt-level bootstrap on test images whose cast masks look clean.

Rules fixed BEFORE looking at any timing result (2026-12-08):
  clip  = share of the object-touching shadow cut off by the 0.5*sqrt(A) band        -> clean if <= 0.25
  spill = share of the cast mask in shadow components not touching the object        -> clean if <= 0.25
  area  = cast area / object area (large = building/wall shade swallowed by the band) -> clean if <= 1.0
Subsets: all, clean (all three rules), not-clean, and each rule alone.
Usage: python sensitivity.py <unzipped mask root> <per_image_v3 dir> <out dir>
"""
import csv, gzip, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from cast_check import variants  # same definitions as the local check

root, per_image, out = map(Path, sys.argv[1:4])
P = Path("/Users/mayankgarg/Downloads/Computer Vision/Project")
L = lambda p: np.asarray(Image.open(p).convert("L")) > 127

stems = sorted({r["stem"] for r in csv.DictReader(gzip.open(per_image / "dec2_l1.csv.gz", "rt"))})
rows = []
for s in stems:
    ob = L(root / "pass1/labels/object/masks" / f"{s}.png")
    sh = L(root / "pass1/labels_v2/shadow/masks" / f"{s}.png")
    _, st = variants(sh, ob)
    st["stem"] = s
    rows.append(st)
out.mkdir(parents=True, exist_ok=True)
with open(out / "mask_stats.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["stem", "spill", "clip", "cur_area", "ext_area"], extrasaction="ignore")
    w.writeheader(); w.writerows(rows)

ok = lambda r, k, t: k in r and r[k] <= t
rules = {
    "clip": lambda r: ok(r, "clip", 0.25),
    "spill": lambda r: ok(r, "spill", 0.25),
    "area": lambda r: ok(r, "cur_area", 1.0),
}
subsets = {"all": stems,
           "clean": [r["stem"] for r in rows if all(f(r) for f in rules.values())]}
subsets["not_clean"] = sorted(set(stems) - set(subsets["clean"]))
for k, f in rules.items():
    subsets[f"{k}_only"] = [r["stem"] for r in rows if f(r)]
for name, keep in subsets.items():
    print(f"{name:12s} {len(keep):3d} images")

for name, keep in subsets.items():
    d = out / name / "per_image"
    d.mkdir(parents=True, exist_ok=True)
    keep = set(keep)
    for f in per_image.glob("*.csv.gz"):
        with gzip.open(f, "rt") as fi, gzip.open(d / f.name, "wt", newline="") as fo:
            rd = csv.DictReader(fi); wr = csv.DictWriter(fo, fieldnames=rd.fieldnames); wr.writeheader()
            wr.writerows(r for r in rd if r["stem"] in keep)
    res = subprocess.run([str(P / ".venv/bin/python"), "bootstrap.py", str(d), "--out", str(out / name)],
                         cwd=P, capture_output=True, text=True)
    (out / name / "bootstrap.log").write_text(res.stdout + res.stderr)
    m = subprocess.run([str(P / ".venv/bin/python"), str(Path(__file__).parent.parent / "matched.py"), str(d),
                        str(P / "results/cast_scores_v3.csv")], cwd=P, capture_output=True, text=True,
                       env={**__import__("os").environ, "PYTHONPATH": str(P)})
    (out / name / "matched.log").write_text(m.stdout + m.stderr)
    print(f"--- {name}\n" + "\n".join(l for l in res.stdout.splitlines() if "cast   - object" in l)
          + "\n  size-matched:\n" + m.stdout.strip()[-600:])
