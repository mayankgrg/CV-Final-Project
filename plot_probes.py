"""
Figures + emergence table from probe.py results.

    python plot_probes.py results/probes.csv --out results/figs [--metric ap] \
        [--control results/probes_random.csv]       # adds random-weights U-Net curves

Writes
    heatmap_<metric>.png     one panel per label: U-Net layer (rows, network order) x step (cols)
    emergence_<metric>.png   best layer's score per step: (A) shadow vs object vs dark,
                             (B) shadow vs cast shadow vs dark-non-shadow
    emergence_<metric>.csv   per label and step: best layer, score, score / label's max
and prints the first step where each label reaches 50% / 90% of its own best score
("when does the model know where the shadow is, compared with the object?").
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

LAYERS = ["enc1_l1", "enc1_l2", "enc2_l1", "enc2_l2", "enc3_l1", "enc3_l2", "mid",
          "dec2_l1", "dec2_l2", "dec2_l3", "dec3_l1", "dec3_l2", "dec3_l3",
          "dec4_l1", "dec4_l2", "dec4_l3", "latent"]

# colour follows the label everywhere (validated: panel A and panel B triples pass all-pairs CVD checks)
COLOR = {"shadow": "#257de0", "object": "#f47230", "dark": "#00b894",
         "cast": "#f2a600", "dark_ns": "#ee7fac"}
NICE = {"shadow": "shadow", "object": "object", "dark": "dark pixels",
        "cast": "cast shadow (near object)", "dark_ns": "dark, not shadow"}
BLUES = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def load(path):
    rows = list(csv.DictReader(open(path)))
    labels = list(dict.fromkeys(r["label"] for r in rows))
    steps = sorted({int(r["step"]) for r in rows})
    layers = [l for l in LAYERS if any(r["layer"] == l for r in rows)]
    tsteps = {int(r["step"]): int(r["timestep"]) for r in rows}
    return rows, labels, steps, layers, tsteps


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def heatmaps(rows, labels, steps, layers, metric, out):
    grid = {lab: np.full((len(layers), len(steps)), np.nan) for lab in labels}
    for r in rows:
        if r["layer"] in layers:
            grid[r["label"]][layers.index(r["layer"]), steps.index(int(r["step"]))] = float(r[metric])
    vmax = np.nanmax([np.nanmax(g) for g in grid.values()])
    fig, axes = plt.subplots(1, len(labels), figsize=(3.0 * len(labels) + 1, 5.2), sharey=True,
                             constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, lab in zip(axes, labels):
        im = ax.imshow(grid[lab], cmap=BLUES, vmin=0, vmax=vmax, aspect="auto", interpolation="nearest")
        ax.set_title(NICE.get(lab, lab), color=INK, fontsize=10)
        ax.set_xticks(range(len(steps)))
        ax.set_xticklabels(steps, fontsize=7, color=INK2)
        ax.set_xlabel("denoising step (0 = noise)", color=INK2, fontsize=8)
        ax.set_yticks(range(len(layers)))
        ax.set_yticklabels(layers, fontsize=7, color=INK2)
        for s in ax.spines.values():
            s.set_visible(False)
        b = np.unravel_index(np.nanargmax(grid[lab]), grid[lab].shape)   # mark the best cell
        ax.add_patch(plt.Rectangle((b[1] - .5, b[0] - .5), 1, 1, fill=False, ec=INK, lw=1.5))
    cb = fig.colorbar(im, ax=axes, shrink=0.8)
    cb.set_label(f"probe {metric} (test images)", color=INK2, fontsize=8)
    cb.ax.tick_params(labelsize=7, colors=INK2)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def best_per_step(rows, labels, steps, metric):
    """{label: [(best layer, score), ...] per step}, U-Net layers only (not the latent)."""
    best = {lab: {s: ("", -1.0) for s in steps} for lab in labels}
    for r in rows:
        if r["layer"] == "latent":
            continue
        v, s, lab = float(r[metric]), int(r["step"]), r["label"]
        if v > best[lab][s][1]:
            best[lab][s] = (r["layer"], v)
    return {lab: [best[lab][s] for s in steps] for lab in labels}


def emergence(rows, labels, steps, metric, out_png, out_csv, control=None):
    best = best_per_step(rows, labels, steps, metric)
    ctl = best_per_step(control, labels, steps, metric) if control else None
    latent = defaultdict(dict)
    prior = {}
    for r in rows:
        if r["layer"] == "latent":
            latent[r["label"]][int(r["step"])] = float(r[metric])
        if r.get(f"prior_{metric}"):
            prior[r["label"]] = float(r[f"prior_{metric}"])

    panels = [("A  what the model knows", ["shadow", "object", "dark"]),
              ("B  which shadow, and is it just darkness?", ["shadow", "cast", "dark_ns"])]
    panels = [(t, [l for l in ls if l in labels]) for t, ls in panels]
    panels = [(t, ls) for t, ls in panels if ls]
    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 4.2), sharey=True,
                             constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, (title, labs) in zip(axes, panels):
        style(ax)
        # end labels: keep >= 9 pt apart vertically so close curves don't overprint
        pt_per_unit = 4.2 * 72 * 0.75 / 0.8          # approx: axes ~75% of 4.2 in, y span ~0.8 AP
        offs, last = {}, None
        for v, lab in sorted(((best[lab][-1][1], lab) for lab in labs), reverse=True):
            pos = v * pt_per_unit
            if last is not None:
                pos = min(pos, last - 9)
            offs[lab], last = pos - v * pt_per_unit, pos
        for lab in labs:
            ys = [v for _, v in best[lab]]
            ax.plot(steps, ys, color=COLOR.get(lab, INK), lw=2, marker="o", ms=4, label=NICE.get(lab, lab))
            ax.annotate(NICE.get(lab, lab), (steps[-1], ys[-1]), xytext=(6, offs[lab]), textcoords="offset points",
                        va="center", fontsize=8, color=INK)
            if lab == "shadow" and latent.get(lab):
                ax.plot(steps, [latent[lab].get(s, np.nan) for s in steps], color=COLOR[lab], lw=1.2,
                        ls="--", label="shadow, noisy latent only")
            if lab == "shadow" and prior.get(lab) is not None:
                ax.axhline(prior[lab], color=COLOR[lab], lw=1, ls=":", label="shadow, position prior")
            if ctl and lab in ("shadow", "object") and title.startswith("A"):
                ax.plot(steps, [v for _, v in ctl[lab]], color=COLOR[lab], lw=1.2, ls="-.",
                        label=f"{lab}, random-weights U-Net")
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("denoising step (0 = pure noise, last = final image)", color=INK2, fontsize=8)
        ax.set_xticks(steps)
        ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2)
        ax.set_xlim(steps[0] - 0.3, steps[-1] + 3.5)          # room for end labels
    axes[0].set_ylabel(f"best layer's probe {metric}", color=INK2, fontsize=8)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)

    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "step", "best_layer", metric, "share_of_max"])
        for lab in labels:
            top = max(v for _, v in best[lab])
            for s, (layer, v) in zip(steps, best[lab]):
                w.writerow([lab, s, layer, f"{v:.4f}", f"{v / top:.3f}" if top > 0 else ""])

    print(f"\nwhen each label is decodable ({metric}; first step reaching 50% / 90% of its best):")
    print(f"  {'label':10s} {'50%':>4s} {'90%':>4s}  best (layer, step, score)")
    for lab in labels:
        vals = [v for _, v in best[lab]]
        top = max(vals)
        first = lambda f: next((s for s, v in zip(steps, vals) if v >= f * top), None)
        bi = int(np.argmax(vals))
        print(f"  {lab:10s} {first(.5)!s:>4s} {first(.9)!s:>4s}  {best[lab][bi][0]}, step {steps[bi]}, {top:.3f}")
    if ctl:
        print(f"\nrandom-weights U-Net vs trained ({metric}, best layer), steps 0 / 4 / last:")
        for lab in labels:
            t, c = [v for _, v in best[lab]], [v for _, v in ctl[lab]]
            print(f"  {lab:10s} trained {t[0]:.3f} / {t[min(4, len(t)-1)]:.3f} / {t[-1]:.3f}   "
                  f"random {c[0]:.3f} / {c[min(4, len(c)-1)]:.3f} / {c[-1]:.3f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv")
    p.add_argument("--out", required=True)
    p.add_argument("--metric", default="ap", choices=["ap", "dice", "iou"])
    p.add_argument("--control", default=None, help="probes CSV from the random-weights U-Net (random_control.py)")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, labels, steps, layers, _ = load(args.csv)
    control = load(args.control)[0] if args.control else None
    heatmaps(rows, labels, steps, layers, args.metric, out / f"heatmap_{args.metric}.png")
    if control:
        heatmaps(control, labels, steps, layers, args.metric, out / f"heatmap_{args.metric}_random.png")
    emergence(rows, labels, steps, args.metric, out / f"emergence_{args.metric}.png",
              out / f"emergence_{args.metric}.csv", control)
    print(f"figures -> {out}")


if __name__ == "__main__":
    main()
