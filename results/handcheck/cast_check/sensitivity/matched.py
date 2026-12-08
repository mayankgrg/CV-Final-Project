import sys, csv, numpy as np
from pathlib import Path
sys.path.insert(0, ".")
from bootstrap import load, first_step
from size_check import progress_for
per, stats = sys.argv[1], sys.argv[2]
M, P, layers, steps, labels, stems = load(Path(per), "ap")
st = {r["name"].rsplit(".", 1)[0]: r for r in csv.DictReader(open(stats))}
size = {"object": np.array([float(st[s]["object_fraction"]) for s in stems]),
        "cast": np.array([float(st[s]["cast_score"]) * float(st[s]["object_fraction"]) for s in stems])}
prompts = np.array([int(s.split("_s")[0]) for s in stems]); uniq = np.unique(prompts)
pos = {q: np.where(prompts == q)[0] for q in uniq}; rng = np.random.default_rng(0)
W = np.zeros((2001, len(stems))); W[0] = 1
for b in range(1, 2001):
    for q in rng.choice(uniq, size=len(uniq), replace=True): W[b, pos[q]] += 1
edges = [0, 0.06, 0.12, 0.45]
for g in range(3):
    e = {}
    for lab in ("object", "cast"):
        sel = (size[lab] >= edges[g]) & (size[lab] < edges[g+1])
        prog, _ = progress_for(M, P, W * sel[None, :], labels, lab)
        e[lab] = (first_step(prog, steps, .5), first_step(prog, steps, .9), sel.sum())
    for k, thr in ((0, "50%"), (1, "90%")):
        d = e["cast"][k] - e["object"][k]
        print(f"size {edges[g]:.2f}-{edges[g+1]:.2f} (n obj {e['object'][2]}, cast {e['cast'][2]}) {thr}: "
              f"cast-object {d[0]:+.0f} [{np.nanpercentile(d[1:],2.5):+.0f}, {np.nanpercentile(d[1:],97.5):+.0f}] P(later)={np.mean(d[1:]>0):.2f}")
