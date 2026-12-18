"""Cohen's kappa (plain, weighted), Gwet AC1 and raw agreement for every pair of raters.
Usage: python agreement.py human_ratings.csv llm_ratings.csv
Raters: A1, A2 (humans), LLM (blind Claude agent), HUMAN = human consensus (agreed rating, else the worse one).
Also: humans re-scored on images where their notes are not word-for-word copies (independence check)."""
import csv, sys
from collections import defaultdict
from itertools import combinations
import numpy as np

CATS = ["g", "o", "p"]


def idx(v): return np.array([CATS.index(x) for x in v])


def kappa(a, b, weighted=False):
    a, b = idx(a), idx(b)
    w = (1 - np.abs(np.subtract.outer(range(3), range(3))) / 2) if weighted else np.eye(3)
    po = w[a, b].mean(); pa, pb = np.bincount(a, minlength=3) / len(a), np.bincount(b, minlength=3) / len(b)
    pe = (w * np.outer(pa, pb)).sum()
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def ac1(a, b):
    a, b = idx(a), idx(b); po = (a == b).mean()
    pi = (np.bincount(a, minlength=3) + np.bincount(b, minlength=3)) / (2 * len(a))
    pe = (pi * (1 - pi)).sum() / 2
    return (po - pe) / (1 - pe)


def ci(fn, a, b, n=2000):
    rng = np.random.default_rng(0); a, b = np.array(a), np.array(b); v = []
    for _ in range(n):
        i = rng.integers(0, len(a), len(a)); x = fn(list(a[i]), list(b[i]))
        if np.isfinite(x): v.append(x)
    return np.percentile(v, [2.5, 97.5])


R = defaultdict(dict)
for f in sys.argv[1:]:
    for r in csv.DictReader(open(f)):
        if r["annotator"] in ("A1", "A2", "LLM"):
            R[r["annotator"]][r["stem"]] = r
for s in R["A1"]:                                         # human consensus
    R["HUMAN"][s] = {}
    for f in ("shadow", "cast"):
        x, y = R["A1"][s][f], R["A2"].get(s, {}).get(f, "")
        R["HUMAN"][s][f] = (x if x == y else max(x, y, key=CATS.index)) if x and y else ""


def report(p, q, f, stems=None, tag=""):
    ss = [s for s in (stems or R[p]) if R[p].get(s, {}).get(f) and R[q].get(s, {}).get(f)]
    a = [R[p][s][f] for s in ss]; b = [R[q][s][f] for s in ss]
    k, (kl, kh) = kappa(a, b), ci(kappa, a, b)
    kw, (wl, wh) = kappa(a, b, True), ci(lambda x, y: kappa(x, y, True), a, b)
    g, (gl, gh) = ac1(a, b), ci(ac1, a, b)
    us = np.mean([(x == "p") == (y == "p") for x, y in zip(a, b)])
    print(f"  {p:5s} vs {q:5s} {f:6s} n={len(ss):2d}{tag} | agree {np.mean([x == y for x, y in zip(a, b)])*100:3.0f}%"
          f" | kappa {k:5.2f} [{kl:5.2f},{kh:5.2f}] | weighted {kw:5.2f} [{wl:5.2f},{wh:5.2f}]"
          f" | AC1 {g:5.2f} [{gl:5.2f},{gh:5.2f}] | usable-vs-poor agree {us*100:3.0f}%")


for f in ("shadow", "cast"):
    print(f"\n== {f.upper()} mask ==")
    for p, q in [("A1", "A2"), ("LLM", "A1"), ("LLM", "A2"), ("LLM", "HUMAN")]:
        report(p, q, f)
    indep = [s for s in R["A1"] if not (R["A1"][s]["notes"].strip() and
                                        R["A1"][s]["notes"].strip().lower() == R["A2"][s]["notes"].strip().lower())]
    report("A1", "A2", f, indep, tag=" (notes not copied)")

print("\nrating counts (g/o/p/skip):")
for r in ("A1", "A2", "LLM", "HUMAN"):
    for f in ("shadow", "cast"):
        v = [R[r][s][f] for s in R["A1"]]
        print(f"  {r:5s} {f:6s} " + " ".join(f"{c}={v.count(c)}" for c in CATS) + f" skip={v.count('')}")
