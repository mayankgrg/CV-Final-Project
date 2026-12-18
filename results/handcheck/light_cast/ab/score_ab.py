"""Unblind the cast-mask A/B rating (old band rule vs new light-direction rule).

Usage: python score_ab.py ab_ratings.csv
Per annotator and pooled: new better / same / old better, sign test (ties dropped),
agreement between annotators (raw + Cohen's kappa on new/same/old), and the images where both preferred old.
"""
import csv, json, sys
from collections import defaultdict
from math import comb
from pathlib import Path
import numpy as np

H = Path(__file__).parent
key = json.load(open(H / "key_DO_NOT_OPEN.json"))
R = defaultdict(dict)
for r in csv.DictReader(open(sys.argv[1])):
    if r["choice"]:
        c = r["choice"]
        R[r["annotator"]][r["stem"]] = "same" if c == "same" else key[r["stem"]][c]   # 'new' / 'old' / 'same'


def sign_p(k, n):        # two-sided exact sign test
    if n == 0:
        return float("nan")
    p = sum(comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * p)


def kappa(a, b, cats=("new", "same", "old")):
    a, b = np.array([cats.index(x) for x in a]), np.array([cats.index(x) for x in b])
    po = (a == b).mean(); pa, pb = np.bincount(a, minlength=3) / len(a), np.bincount(b, minlength=3) / len(b)
    pe = (pa * pb).sum()
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


print("NEW = light-direction rule, OLD = current band rule\n")
for a in [x for x in ("A1", "A2") if R[x]]:
    v = list(R[a].values()); nw, od, sm = v.count("new"), v.count("old"), v.count("same")
    print(f"{a}: n={len(v)} | new better {nw} | same {sm} | old better {od} | sign test p={sign_p(nw, nw + od):.3g}")

both = sorted(set(R["A1"]) & set(R["A2"]))
if not both:
    sys.exit("\n(one annotator only: no consensus / agreement)")
pool = defaultdict(int)
for s in both:
    x, y = R["A1"][s], R["A2"][s]
    # per-image consensus: agree -> that; one 'same' -> the other; new vs old -> tie
    c = x if x == y else (y if x == "same" else x if y == "same" else "same")
    pool[c] += 1
print(f"\nconsensus over {len(both)} images: new better {pool['new']} | same {pool['same']} | old better {pool['old']}"
      f" | sign test p={sign_p(pool['new'], pool['new'] + pool['old']):.3g}")
a = [R["A1"][s] for s in both]; b = [R["A2"][s] for s in both]
print(f"annotator agreement: raw {np.mean([x == y for x, y in zip(a, b)])*100:.0f}% | Cohen's kappa {kappa(a, b):.2f}")
print("images where both preferred OLD:", [s for s in both if R["A1"][s] == R["A2"][s] == "old"])
