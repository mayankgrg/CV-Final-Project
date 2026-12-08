"""
Size / difficulty check (task 3.5): is a label "late" only because its regions are small?

    python size_check.py results/per_image --stats results/cast_scores.csv --out results/figs [--metric ap]

Test images are split into equal-count bins (terciles) by the size of each label's own region:
object -> object_fraction, cast -> cast area (cast_score x object_fraction), shadow -> shadow_fraction
(columns of shadow_score.py's cast_scores.csv). Inside every bin, the same analysis as bootstrap.py
is run (best U-Net layer per step, progress from the position prior, 95% bootstrap CI over prompts),
and the first step reaching 50% / 90% progress is reported.

If small objects emerge as late as cast shadows do, the cast-shadow delay is a size effect;
if cast shadows of a given size still come later than objects of the same size, it is not.

Writes size_check_<metric>.csv and size_check_<metric>.png; prints a table.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bootstrap import load, weighted_mean, first_step
from plot_probes import COLOR, NICE, INK, INK2, style


def progress_for(M, P, W, labels, lab):
    j = labels.index(lab)
    best = np.nanmax(weighted_mean(M[:, :, j], W), axis=0)      # [step, B]
    prior = weighted_mean(P[j], W)                                # [B]
    top = np.nanmax(best, axis=0)
    return ((best - prior) / (top - prior)).T, best.T              # [B, step]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("per_image")
    p.add_argument("--stats", required=True, help="cast_scores.csv from shadow_score.py (pass 1)")
    p.add_argument("--out", required=True)
    p.add_argument("--metric", default="ap", choices=["ap", "dice"])
    p.add_argument("--bins", type=int, default=3)
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    M, P, layers, steps, labels, stems = load(Path(args.per_image), args.metric)
    st = {r["name"].rsplit(".", 1)[0]: r for r in csv.DictReader(open(args.stats))}
    miss = [s for s in stems if s not in st]
    if miss:
        raise SystemExit(f"{len(miss)} test images missing from {args.stats}, e.g. {miss[:3]}")
    size = {
        "object": np.array([float(st[s]["object_fraction"]) for s in stems]),
        "cast": np.array([float(st[s]["cast_score"]) * float(st[s]["object_fraction"]) for s in stems]),
        "shadow": np.array([float(st[s]["shadow_fraction"]) for s in stems]),
    }

    prompts = np.array([int(s.split("_s")[0]) for s in stems])
    uniq = np.unique(prompts)
    pos = {q: np.where(prompts == q)[0] for q in uniq}
    rng = np.random.default_rng(args.seed)
    W = np.zeros((args.n + 1, len(stems)))
    W[0] = 1
    for b in range(1, args.n + 1):
        for q in rng.choice(uniq, size=len(uniq), replace=True):
            W[b, pos[q]] += 1

    lo = lambda x: np.nanpercentile(x, 2.5, axis=0)
    hi = lambda x: np.nanpercentile(x, 97.5, axis=0)
    rows, curves = [], {}
    print(f"{len(stems)} test images, metric {args.metric}, {args.bins} size bins per label "
          f"(size = share of image area)\n")
    print(f"  {'label':7s} {'bin':>3s} {'size range':>17s} {'n':>4s}   {'50% step':>13s}   {'90% step':>13s}   "
          f"{'score@0':>7s} {'score@end':>9s}")
    for lab in ("object", "cast", "shadow"):
        if lab not in labels:
            continue
        edges = np.quantile(size[lab], np.linspace(0, 1, args.bins + 1))
        bin_of = np.clip(np.searchsorted(edges, size[lab], side="right") - 1, 0, args.bins - 1)
        for g in range(args.bins):
            sel = bin_of == g
            prog, best = progress_for(M, P, W * sel[None, :], labels, lab)
            e50, e90 = first_step(prog, steps, 0.5), first_step(prog, steps, 0.9)
            curves[(lab, g)] = (prog[0], lo(prog[1:]), hi(prog[1:]))
            rng_txt = f"{edges[g]:.3f}-{edges[g + 1]:.3f}"
            rows.append([lab, g, f"{edges[g]:.4f}", f"{edges[g + 1]:.4f}", int(sel.sum()),
                         e50[0], lo(e50[1:]), hi(e50[1:]), e90[0], lo(e90[1:]), hi(e90[1:]),
                         f"{best[0, 0]:.4f}", f"{best[0, -1]:.4f}"])
            print(f"  {lab:7s} {g:3d} {rng_txt:>17s} {sel.sum():4d}   "
                  f"{e50[0]:3.0f} [{lo(e50[1:]):2.0f},{hi(e50[1:]):3.0f}]   {e90[0]:3.0f} [{lo(e90[1:]):2.0f},{hi(e90[1:]):3.0f}]   "
                  f"{best[0, 0]:7.3f} {best[0, -1]:9.3f}")
        print()

    with open(out / f"size_check_{args.metric}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "bin", "size_lo", "size_hi", "n", "step50", "step50_lo", "step50_hi",
                    "step90", "step90_lo", "step90_hi", "score_step0", "score_last"])
        w.writerows(rows)

    # figure: one panel per label, one curve per size bin (light = small, dark = large)
    labs = [l for l in ("object", "cast", "shadow") if l in labels]
    fig, axes = plt.subplots(1, len(labs), figsize=(4.4 * len(labs), 3.8), sharey=True, constrained_layout=True)
    names = ["small", "medium", "large"] if args.bins == 3 else [f"bin {g}" for g in range(args.bins)]
    for ax, lab in zip(np.atleast_1d(axes), labs):
        style(ax)
        base = np.array(matplotlib.colors.to_rgb(COLOR[lab]))
        for g in range(args.bins):
            shade = 0.35 + 0.65 * g / max(args.bins - 1, 1)          # light -> full colour
            col = 1 - shade * (1 - base)
            mid, l, h = curves[(lab, g)]
            ax.fill_between(steps, l, h, color=col, alpha=0.15, lw=0)
            ax.plot(steps, mid, color=col, lw=2, marker="o", ms=3, label=names[g])
        for thr in (0.5, 0.9):
            ax.axhline(thr, color=INK2, lw=0.8, ls=":")
        ax.set_ylim(0, 1.08)
        ax.set_xticks(steps[::2])
        ax.set_title(f"{NICE[lab]}, by its own size", color=INK, fontsize=10, loc="left")
        ax.set_xlabel("denoising step", color=INK2, fontsize=8)
        ax.legend(frameon=False, fontsize=8, loc="lower right", title="region size", title_fontsize=8)
    np.atleast_1d(axes)[0].set_ylabel(f"progress from position prior to best ({args.metric})", color=INK2, fontsize=8)
    fig.savefig(out / f"size_check_{args.metric}.png", dpi=200)
    plt.close(fig)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
