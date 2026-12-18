"""Score the 2-annotator human label check.

Usage: python score.py human_ratings.csv        (exported from rate.html)
0. Inter-annotator agreement: raw agreement, Cohen's kappa, weighted kappa, Gwet's AC1, 95% bootstrap CIs.
1. How often the automatic masks are good / okay / poor (consensus, and each annotator).
2. Probe scores (per-image AP, held-out) on images whose mask was rated Good vs the rest.
3. The cast-vs-object timing re-run (bootstrap) on images whose cast mask was rated Good.
Consensus = the 'final' rows from the Agreement step; if missing, the agreed rating, else the worse of the two.
Also accepts the old 1-annotator file (stem,shadow,cast,notes).
"""
import csv, gzip, re, subprocess, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

P = Path("/Users/mayankgarg/Downloads/Computer Vision/Project")
H = Path(__file__).parent
PER = P / "results/per_image_v3"
LAYER = {"shadow": "dec3_l2", "cast": "dec2_l1", "object": "dec2_l1"}   # best layers (heatmap boxes)
NAME = {"g": "Good", "o": "Okay", "p": "Poor"}
CATS = ["g", "o", "p"]
FIELDS = ("shadow", "cast")


def kappa(a, b, weighted=False):
    a, b = np.array([CATS.index(x) for x in a]), np.array([CATS.index(x) for x in b])
    w = (1 - np.abs(np.subtract.outer(range(3), range(3))) / 2) if weighted else np.eye(3)
    po = w[a, b].mean()
    pa, pb = np.bincount(a, minlength=3) / len(a), np.bincount(b, minlength=3) / len(b)
    pe = (w * np.outer(pa, pb)).sum()
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def ac1(a, b):
    """Gwet's AC1: like kappa but stable when one category dominates (e.g. almost everything 'Good')."""
    a, b = np.array([CATS.index(x) for x in a]), np.array([CATS.index(x) for x in b])
    po = (a == b).mean()
    pi = (np.bincount(a, minlength=3) + np.bincount(b, minlength=3)) / (2 * len(a))
    pe = (pi * (1 - pi)).sum() / 2
    return (po - pe) / (1 - pe)


def ci(fn, a, b, n=2000, seed=0):
    rng = np.random.default_rng(seed); a, b = np.array(a), np.array(b); v = []
    for _ in range(n):
        i = rng.integers(0, len(a), len(a))
        try:
            x = fn(list(a[i]), list(b[i]))
            if np.isfinite(x):
                v.append(x)
        except ZeroDivisionError:
            pass
    return np.percentile(v, [2.5, 97.5])


rows = list(csv.DictReader(open(sys.argv[1])))
R = defaultdict(dict)                                   # R[annotator][stem] = row
names = {}
for r in rows:
    a = r.get("annotator") or "A1"
    R[a][r["stem"]] = r                                 # a blank field = that annotator skipped it
    if r.get("name"):
        names[a] = r["name"]
two = "A1" in R and "A2" in R
anns = ["A1", "A2"] if two else ["A1"]
# per field: images every annotator rated (skips are excluded field by field)
SF = {f: sorted(s for s in R["A1"] if all(R[a].get(s, {}).get(f) for a in anns)) for f in FIELDS}
stems = sorted(set(SF["shadow"]) | set(SF["cast"]))
nm = lambda a: names.get(a) or {"A1": "annotator 1", "A2": "annotator 2"}[a]

cons = defaultdict(dict)
for f in FIELDS:
    for s in SF[f]:
        if not two:
            cons[s][f] = R["A1"][s][f]
        elif s in R["final"] and R["final"][s][f]:
            cons[s][f] = R["final"][s][f]
        else:
            x, y = R["A1"][s][f], R["A2"][s][f]
            cons[s][f] = x if x == y else max(x, y, key=CATS.index)     # unresolved: the worse rating

print(f"images in file: {len(R['A1'])}" + (f"  ({nm('A1')}, {nm('A2')})" if two else ""))
for f in FIELDS:
    skipped = {a: sorted(s for s in R["A1"] if not R[a].get(s, {}).get(f)) for a in anns}
    anyskip = sorted(set().union(*skipped.values()))
    print(f"   {f:6s}: rated by {'both' if two else 'the annotator'} {len(SF[f])} | skipped by someone {len(anyskip)}"
          + "".join(f" | {nm(a)} skipped {len(v)}" for a, v in skipped.items()))
print("   finals from the Agreement step:", "yes" if R.get("final") else "none (disagreements -> the worse rating)", "\n")

if two:
    print("0) INTER-ANNOTATOR AGREEMENT (independent ratings, before the Agreement step)")
    for f in FIELDS:
        a = [R["A1"][s][f] for s in SF[f]]; b = [R["A2"][s][f] for s in SF[f]]
        print(f"   {f:6s}: n = {len(a)} images rated by both")
        agree = np.mean([x == y for x, y in zip(a, b)])
        k, kw, g = kappa(a, b), kappa(a, b, True), ac1(a, b)
        lo, hi = ci(kappa, a, b); lw, hw = ci(lambda x, y: kappa(x, y, True), a, b); lg, hg = ci(ac1, a, b)
        print(f"   {f:6s}: raw agreement {agree*100:.0f}% | Cohen's kappa {k:.2f} [{lo:.2f}, {hi:.2f}]"
              f" | weighted kappa {kw:.2f} [{lw:.2f}, {hw:.2f}] | Gwet AC1 {g:.2f} [{lg:.2f}, {hg:.2f}]")
        print(f"           confusion ({nm('A1')} rows x {nm('A2')} cols, Good/Okay/Poor):")
        for c in CATS:
            print("             " + NAME[c].ljust(5) + " " + " ".join(f"{sum(1 for x, y in zip(a, b) if x == c and y == d):3d}" for d in CATS))
        print(f"           'usable' (Good or Okay vs Poor) agreement {np.mean([(x == 'p') == (y == 'p') for x, y in zip(a, b)])*100:.0f}%")
    print("   kappa guide: <0.20 slight, 0.21-0.40 fair, 0.41-0.60 moderate, 0.61-0.80 substantial, >0.80 almost perfect\n")

print("1) HOW GOOD ARE THE AUTOMATIC MASKS")
for f in FIELDS:
    for who, src in [("consensus", cons)] + ([(nm("A1"), R["A1"]), (nm("A2"), R["A2"])] if two else []):
        c = Counter(src[s][f] for s in SF[f]); n = sum(c.values())
        print(f"   {f:6s} {who:12s}: " + "  ".join(f"{NAME[k]} {c[k]:2d} ({c[k]/n*100:3.0f}%)" for k in CATS)
              + f"   -> usable (Good+Okay) {100*(c['g']+c['o'])/n:.0f}%")

ap = {}
for lab, L in LAYER.items():
    for r in csv.DictReader(gzip.open(PER / f"{L}.csv.gz", "rt")):
        if r["label"] == lab and r["ap"] not in ("", "nan"):
            ap[(lab, int(r["step"]), r["stem"])] = float(r["ap"])

print("\n2) PROBE SCORE (mean per-image AP) ON GOOD vs NOT-GOOD MASKS (consensus)")
for lab in FIELDS:
    good = [s for s in SF[lab] if cons[s][lab] == "g"]; rest = [s for s in SF[lab] if cons[s][lab] != "g"]
    print(f"   {lab}:")
    for st in (0, 4, 14):
        m = lambda ss: np.mean([ap[(lab, st, s)] for s in ss if (lab, st, s) in ap]) if ss else float("nan")
        print(f"     step {st:2d}:  Good masks {m(good):.2f} (n={len(good)})   Okay/Poor masks {m(rest):.2f} (n={len(rest)})"
              f"   all {m(SF[lab]):.2f}")

print("\n3) TIMING (cast vs object) ON IMAGES WITH A GOOD CAST MASK (consensus)")
keep = {s for s in SF["cast"] if cons[s]["cast"] == "g"}
d = H / "subset_good_cast" / "per_image"; d.mkdir(parents=True, exist_ok=True)
for f in PER.glob("*.csv.gz"):
    with gzip.open(f, "rt") as fi, gzip.open(d / f.name, "wt", newline="") as fo:
        rd = csv.DictReader(fi); wr = csv.DictWriter(fo, fieldnames=rd.fieldnames); wr.writeheader()
        wr.writerows(r for r in rd if r["stem"] in keep)
res = subprocess.run([str(P / ".venv/bin/python"), "bootstrap.py", str(d), "--out", str(H / "subset_good_cast")],
                     cwd=P, capture_output=True, text=True)
(H / "subset_good_cast" / "bootstrap.log").write_text(res.stdout + res.stderr)
lines = [l for l in res.stdout.splitlines() if re.search(r"cast\s+-\s+object", l)]
print("   n =", len(keep), "images (small sample: wide interval expected)")
print("   " + ("\n   ".join(lines) if lines else "(see subset_good_cast/bootstrap.log)"))
