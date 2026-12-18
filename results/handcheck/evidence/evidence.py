"""Evidence figures: (A) sample images with label, probe guess and per-image AP; (B) all 244 test images vs chance."""
import csv, gzip, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = Path("/Users/mayankgarg/Downloads/Computer Vision/Project"); sys.path.insert(0, str(P))
from qualitative import apply_probe, ramp
from probe import average_precision
S = Path("/private/tmp/claude-501/s/041342516271/scratchpad")
OUT = S / "evidence"; LAYER = "dec3_l2"; RES = 128
TM = S / "testmasks/pass1/labels_v2/shadow/masks"

def label(stem):  # same as probe.py load_labels
    return np.asarray(Image.open(TM / f"{stem}.png").convert("L").resize((RES, RES), Image.BOX), np.float32) / 255

# ---------- B: per-image AP on all 244 test images vs chance ----------
rows = [r for r in csv.DictReader(gzip.open(P / f"results/per_image_v3/{LAYER}.csv.gz", "rt")) if r["label"] == "shadow"]
ap = {(int(r["step"]), r["stem"]): float(r["ap"]) for r in rows if r["ap"] not in ("", "nan")}
stems = sorted({s for _, s in ap})
chance = {s: float((label(s) >= 0.5).mean()) for s in stems}   # AP of a blind guess = shadow share
stems = [s for s in stems if chance[s] > 0]
for st in (0, 4, 14):
    a = np.array([ap[(st, s)] for s in stems if (st, s) in ap]); c = np.array([chance[s] for s in stems if (st, s) in ap])
    print(f"step {st:2d}: n={len(a)} median AP {np.median(a):.2f} | median chance {np.median(c):.2f} | "
          f"beats chance on {np.mean(a > c)*100:.0f}% of images | beats 2x chance on {np.mean(a > 2*c)*100:.0f}%")

fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for ax, st in zip(axs, (0, 14)):
    c = np.array([chance[s] for s in stems]); a = np.array([ap[(st, s)] for s in stems])
    ax.scatter(c, a, s=14, color="#2a78d6", alpha=.7, edgecolor="white", linewidth=.4)
    ax.plot([0, 1], [0, 1], color="#888", lw=1, ls="--"); ax.text(.62, .55, "chance line\n(blind guess)", color="#666", fontsize=8)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("chance AP = share of image that is shadow")
    ax.set_title(f"step {st}{' (image is still pure noise)' if st == 0 else ' (final step)'}: "
                 f"{np.mean(a > c)*100:.0f}% of images above the line", fontsize=10)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
axs[0].set_ylabel("probe AP on that image")
fig.suptitle("Each dot = one held-out test image (244). Above the dashed line = probe beats a blind guess.", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "evidence_all_images.png", dpi=150)

# ---------- A: samples ----------
W = torch.load(P / "results/probes_v3_weights.pt", map_location="cpu", weights_only=True)
samples = ["00004_s4", "00008_s1000008", "00003_s1000003"]
preds = {}
for s in samples:
    d = torch.load(S / f"mini/activations/{s}.pt", map_location="cpu", weights_only=True, mmap=True)
    steps = list(d["steps"])
    for st in (0, 14):
        pr = W[(LAYER, st)]
        preds[(s, st)] = apply_probe(d["acts"][LAYER][steps.index(st)], pr, pr["labels"].index("shadow"), RES)

def myap(p, y): return average_precision(torch.tensor(p), torch.tensor(y))
fig, axs = plt.subplots(len(samples), 4, figsize=(12, 3.1 * len(samples)))
for i, s in enumerate(samples):
    img = np.asarray(Image.open(S / f"mini/images/{s}.png").convert("RGB"))
    y = label(s); grey = np.asarray(Image.fromarray(img).convert("L").resize((RES, RES))) / 255
    axs[i, 0].imshow(img); axs[i, 0].set_title("generated image", fontsize=9)
    axs[i, 1].imshow(grey, cmap="gray", vmin=-.3, vmax=1.4); axs[i, 1].imshow(y, cmap=ramp("#2a78d6"), vmin=0, vmax=1)
    axs[i, 1].set_title(f"answer key: SILT shadow mask\n(blind-guess AP = {chance[s]:.2f})", fontsize=9)
    for k, st in enumerate((0, 14)):
        a_local = myap(preds[(s, st)], y)
        axs[i, 2 + k].imshow(grey, cmap="gray", vmin=-.3, vmax=1.4)
        axs[i, 2 + k].imshow(preds[(s, st)], cmap=ramp("#2a78d6"), vmin=.25, vmax=1)
        axs[i, 2 + k].set_title(f"probe guess at step {st}\nAP = {a_local:.2f} (HPC: {ap[(st, s)]:.2f})", fontsize=9)
    for ax in axs[i]: ax.axis("off")
fig.tight_layout(); fig.savefig(OUT / "evidence_samples.png", dpi=130)

# wrong-image control: score each sample's step-14 guess against ANOTHER image's answer key
print("\nwrong-image control (step 14):")
for s in samples:
    right = myap(preds[(s, 14)], label(s))
    wrong = [myap(preds[(s, 14)], label(o)) for o in samples if o != s]
    print(f"  {s}: right key {right:.2f} | other images' keys {', '.join(f'{w:.2f}' for w in wrong)}")
