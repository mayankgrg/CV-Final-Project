"""
Bootstrap error bars for the probe results (task 3.4).

    python bootstrap.py results/per_image --out results/figs [--metric ap|dice] [--baseline prior|zero] [--n 2000] \
        [--compare cast:object shadow:object]

Input: the folder written by  probe.py --per-image DIR  (one <layer>.csv.gz per layer + prior.csv.gz).
Test images are resampled BY PROMPT (both seeds of a prompt stay together), with replacement.
In every resample, for each label and step the best U-Net layer is picked again (the latent is
left out, as in plot_probes.py), then

    progress(step) = (best score - prior) / (best score over steps - prior)

where prior = the position-prior score (average training mask) on the same resample. The
emergence step of a label is the first step where progress >= 0.5 / 0.9.

Note: the score here is the MEAN PER-IMAGE metric (AP: mean over images that contain the label),
not the pooled-pixel AP of probes.csv, so absolute numbers differ a little from that file.

Writes
    bootstrap_<metric>.csv            label, step, best score, 95% CI, progress, 95% CI
    bootstrap_<metric>_emergence.csv  label, threshold, step (full data), 95% CI of the step
    bootstrap_<metric>_gaps.csv       e.g. cast - object emergence step: mean, 95% CI, P(gap > 0)
    emergence_ci_<metric>.png         progress curves with 95% bands
and prints the gaps.
"""

from __future__ import annotations

import argparse
import csv
import gzip
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_probes import COLOR, NICE, INK, INK2, style

LAYERS = ["enc1_l1", "enc1_l2", "enc2_l1", "enc2_l2", "enc3_l1", "enc3_l2", "mid",
          "dec2_l1", "dec2_l2", "dec2_l3", "dec3_l1", "dec3_l2", "dec3_l3",
          "dec4_l1", "dec4_l2", "dec4_l3"]


def read_gz(path):
    with gzip.open(path, "rt") as fh:
        return list(csv.DictReader(fh))


def load(folder: Path, metric: str):
    """M [layer, step, label, image], P [label, image], plus names."""
    layers = [l for l in LAYERS if (folder / f"{l}.csv.gz").exists()]
    if not layers:
        raise SystemExit(f"no <layer>.csv.gz in {folder}")
    first = read_gz(folder / f"{layers[0]}.csv.gz")
    steps = sorted({int(r["step"]) for r in first})
    labels = list(dict.fromkeys(r["label"] for r in first))
    stems = list(dict.fromkeys(r["stem"] for r in first))
    si, li, ii = ({v: i for i, v in enumerate(x)} for x in (steps, labels, stems))
    M = np.full((len(layers), len(steps), len(labels), len(stems)), np.nan)
    for a, layer in enumerate(layers):
        rows = first if a == 0 else read_gz(folder / f"{layer}.csv.gz")
        for r in rows:
            M[a, si[int(r["step"])], li[r["label"]], ii[r["stem"]]] = float(r[metric])
    P = np.full((len(labels), len(stems)), np.nan)
    for r in read_gz(folder / "prior.csv.gz"):
        if r["label"] in li and r["stem"] in ii:
            P[li[r["label"]], ii[r["stem"]]] = float(r[metric])
    missing = [l for l in LAYERS if l not in layers]
    if missing:
        print(f"warning: no per-image file for {missing} (unfinished run?)")
    return M, P, layers, steps, labels, stems


def weighted_mean(X, W):
    """X [..., N] with NaN = not counted, W [B, N] -> [..., B]."""
    ok = ~np.isnan(X)
    num = np.tensordot(np.where(ok, X, 0.0), W, axes=([-1], [1]))
    den = np.tensordot(ok.astype(float), W, axes=([-1], [1]))
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def first_step(progress, steps, thr):
    """progress [..., S] -> first step index value reaching thr (np.nan if never)."""
    hit = progress >= thr
    idx = np.argmax(hit, axis=-1)
    out = np.asarray(steps, dtype=float)[idx]
    return np.where(hit.any(axis=-1), out, np.nan)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("per_image", help="folder from probe.py --per-image")
    p.add_argument("--out", required=True)
    p.add_argument("--metric", default="ap", choices=["ap", "dice"])
    p.add_argument("--baseline", default="prior", choices=["prior", "zero"],
                   help="progress measured from the position prior (default) or from 0 (= share of max, as plot_probes.py)")
    p.add_argument("--n", type=int, default=2000, help="bootstrap resamples")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--compare", nargs="+", default=["cast:object", "shadow:object", "cast:shadow"],
                   help="emergence-step gaps a:b = step(a) - step(b)")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    M, P, layers, steps, labels, stems = load(Path(args.per_image), args.metric)
    prompts = np.array([int(s.split("_s")[0]) for s in stems])
    uniq = np.unique(prompts)
    print(f"{len(stems)} test images, {len(uniq)} prompts, {len(layers)} layers, {len(steps)} steps, "
          f"labels {labels}, metric {args.metric} (mean per image), {args.n} resamples")

    # weights: column 0 = the full data, then n resamples of prompts (counts per image)
    rng = np.random.default_rng(args.seed)
    pos = {q: np.where(prompts == q)[0] for q in uniq}
    W = np.zeros((args.n + 1, len(stems)))
    W[0] = 1
    for b in range(1, args.n + 1):
        for q in rng.choice(uniq, size=len(uniq), replace=True):
            W[b, pos[q]] += 1

    score = weighted_mean(M, W)                         # [layer, step, label, B]
    best = np.nanmax(score, axis=0)                     # [step, label, B]  (layer re-picked per resample)
    prior = weighted_mean(P, W) if args.baseline == "prior" else np.zeros((len(labels), W.shape[0]))
    for j, lab in enumerate(labels):
        gap = (np.nanmax(best[:, j, 0]) - prior[j, 0]) / max(abs(np.nanmax(best[:, j, 0])), 1e-9)
        if gap < 0.2:
            print(f"warning: {lab}: best probe is within {gap:.0%} of the baseline; its progress curve is unstable")
    top = np.nanmax(best, axis=0)                       # [label, B]
    progress = (best - prior[None]) / (top - prior)[None]
    progress = np.moveaxis(progress, 0, -1)             # [label, B, step]
    best_s = np.moveaxis(best, 0, -1)                   # [label, B, step]

    lo, hi = lambda x: np.nanpercentile(x, 2.5, axis=-1), lambda x: np.nanpercentile(x, 97.5, axis=-1)
    with open(out / f"bootstrap_{args.metric}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "step", "score", "score_lo", "score_hi", "progress", "progress_lo", "progress_hi"])
        for j, lab in enumerate(labels):
            for k, s in enumerate(steps):
                bs, pg = best_s[j, 1:, k], progress[j, 1:, k]
                w.writerow([lab, s, f"{best_s[j, 0, k]:.4f}", f"{lo(bs):.4f}", f"{hi(bs):.4f}",
                            f"{progress[j, 0, k]:.3f}", f"{lo(pg):.3f}", f"{hi(pg):.3f}"])

    emerge = {thr: first_step(progress, steps, thr) for thr in (0.5, 0.9)}   # [label, B]
    print(f"\nemergence step (first step with progress >= threshold), full data [95% CI]:")
    with open(out / f"bootstrap_{args.metric}_emergence.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "threshold", "step", "step_lo", "step_hi"])
        for j, lab in enumerate(labels):
            cells = []
            for thr, e in emerge.items():
                w.writerow([lab, thr, e[j, 0], lo(e[j, 1:]), hi(e[j, 1:])])
                cells.append(f"{int(thr * 100)}%: {e[j, 0]:.0f} [{lo(e[j, 1:]):.0f}, {hi(e[j, 1:]):.0f}]")
            print(f"  {lab:8s} " + "   ".join(cells))

    print(f"\ngaps in emergence step (a - b; > 0 means a comes later):")
    with open(out / f"bootstrap_{args.metric}_gaps.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["a", "b", "threshold", "gap", "gap_mean", "gap_lo", "gap_hi", "p_gap_gt_0", "p_gap_lt_0"])
        for pair in args.compare:
            a, b = pair.split(":")
            if a not in labels or b not in labels:
                continue
            ia, ib = labels.index(a), labels.index(b)
            for thr, e in emerge.items():
                g = e[ia] - e[ib]
                gb = g[1:][~np.isnan(g[1:])]
                pgt, plt0 = float((gb > 0).mean()), float((gb < 0).mean())
                w.writerow([a, b, thr, g[0], f"{gb.mean():.2f}", lo(gb), hi(gb), f"{pgt:.3f}", f"{plt0:.3f}"])
                print(f"  {a:6s} - {b:6s} @{int(thr * 100)}%: {g[0]:+.0f} steps  "
                      f"[95% CI {lo(gb):+.0f}, {hi(gb):+.0f}]  P(later)={pgt:.2f}  P(earlier)={plt0:.2f}")

    # figure: progress with 95% bands, shadow / object / cast
    fig, ax = plt.subplots(figsize=(7, 4.2), constrained_layout=True)
    style(ax)
    show = [l for l in ("object", "shadow", "cast") if l in labels]
    ymin = min(0.0, float(np.nanmin(progress[[labels.index(l) for l in show], 0])) - 0.05)
    ymax = 1.08
    pt_per_unit = 4.2 * 72 * 0.75 / (ymax - ymin)
    offs, last = {}, None                                  # stack end labels >= 10 pt apart
    for v, lab in sorted(((progress[labels.index(l), 0, -1], l) for l in show), reverse=True):
        y = v * pt_per_unit if last is None else min(v * pt_per_unit, last - 10)
        offs[lab], last = y - v * pt_per_unit, y
    for lab in show:
        j = labels.index(lab)
        ax.fill_between(steps, lo(progress[j, 1:].T), hi(progress[j, 1:].T), color=COLOR[lab], alpha=0.18, lw=0)
        ax.plot(steps, progress[j, 0], color=COLOR[lab], lw=2, marker="o", ms=4, label=NICE[lab])
        ax.annotate(NICE[lab], (steps[-1], progress[j, 0, -1]), xytext=(6, offs[lab]), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    for thr in (0.5, 0.9):
        ax.axhline(thr, color=INK2, lw=0.8, ls=":")
    ax.set_xticks(steps)
    ax.set_ylim(ymin, ymax)
    ax.set_xlim(steps[0] - 0.3, steps[-1] + 4.5)
    ax.set_xlabel("denoising step (0 = pure noise, last = final image)", color=INK2, fontsize=8)
    ax.set_ylabel(f"progress from {'position prior' if args.baseline == 'prior' else '0'} to best ({args.metric})", color=INK2, fontsize=8)
    ax.set_title("When is each label decodable? (95% bootstrap bands over test prompts)",
                 color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.14), ncol=3)
    fig.savefig(out / f"emergence_ci_{args.metric}.png", dpi=200)
    plt.close(fig)
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
