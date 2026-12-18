"""Beginner-friendly figures: simple_1_story.png (qualitative), simple_2_over_time.png,
simple_3_final_scores.png, simple_4_layers.png (quantitative)."""
import csv, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = Path("/Users/mayankgarg/Downloads/Computer Vision/Project"); sys.path.insert(0, str(P))
from qualitative import apply_probe, ramp, Decoder
S = Path("/private/tmp/claude-501/s/041342516271/scratchpad")
OUT = P / "results/figs_simple"; OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY = "#2a78d6", "#e8833a", "#8a8a8a"

def load(f):
    return [r for r in csv.DictReader(open(P / "results" / f)) if r["layer"] != "latent"]
tr, rd = load("probes_v3.csv"), load("probes_random_v3.csv")
def best(rows, lab, step):
    rs = [r for r in rows if r["label"] == lab and int(r["step"]) == step]
    return max(rs, key=lambda r: float(r["ap"]))

# ---- 2: shadow score over the 15 steps ----
steps = list(range(15))
t = [float(best(tr, "shadow", s)["ap"]) for s in steps]
r = [float(best(rd, "shadow", s)["ap"]) for s in steps]
prior = float(best(tr, "shadow", 0)["prior_ap"]); blind = float(best(tr, "shadow", 0)["base_ap"])
fig, ax = plt.subplots(figsize=(10, 5.5))
ax.axvspan(-0.5, 5.5, color="#f1f1f1"); ax.text(2.5, 0.95, "image still looks like noise", ha="center", color="#666")
ax.plot(steps, t, "-o", color=BLUE, lw=2.5); ax.text(14.6, t[-1], f"trained model  {t[-1]:.2f}", color=BLUE, va="center")
ax.plot(steps, r, "-o", color=ORANGE, lw=2); ax.text(14.6, r[-1], f"random-weights model  {r[-1]:.2f}", color=ORANGE, va="center")
ax.axhline(prior, color=GREY, ls="--"); ax.text(14.6, prior, f"guess from position only  {prior:.2f}", color=GREY, va="center")
ax.axhline(blind, color=GREY, ls=":"); ax.text(14.6, blind, f"blind guess  {blind:.2f}", color=GREY, va="center")
ax.annotate(f"step 0: {t[0]:.2f}\nalready well above\nthe baselines", (0, t[0]), (6.3, 0.58),
            arrowprops=dict(arrowstyle="->", color=BLUE), color=BLUE)
ax.set_xlim(-0.5, 14.5); ax.set_ylim(0, 1); ax.set_xticks(steps)
ax.set_xlabel("denoising step  (0 = pure noise, 14 = finished image)"); ax.set_ylabel("shadow score (AP, 1 = perfect)")
ax.set_title("How well can we find the shadow inside the model at each step?", loc="left")
fig.tight_layout(); fig.savefig(OUT / "simple_2_over_time.png", dpi=140, bbox_inches="tight")

# ---- 3: final-step scores per label ----
labs = [("shadow", "shadow"), ("cast", "shadow next\nto object"), ("object", "object"), ("dark", "any dark\npixels")]
x = np.arange(len(labs)); w = 0.26
vals = {k: [] for k in ("t", "r", "p")}
for lab, _ in labs:
    b = best(tr, lab, 14); vals["t"].append(float(b["ap"])); vals["p"].append(float(b["prior_ap"]))
    vals["r"].append(float(best(rd, lab, 14)["ap"]))
fig, ax = plt.subplots(figsize=(10, 5.5))
for k, off, col, name in (("t", -w, BLUE, "trained model"), ("r", 0, ORANGE, "random-weights model"),
                          ("p", w, GREY, "guess from position only")):
    bars = ax.bar(x + off, vals[k], w * 0.92, color=col, label=name)
    for bb, v in zip(bars, vals[k]):
        ax.text(bb.get_x() + bb.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=11)
for i in range(len(labs)):
    ax.text(i - w, 0.03, f"+{vals['t'][i] - vals['r'][i]:.2f}", ha="center", color="white", fontsize=11, weight="bold")
ax.set_xticks(x, [n for _, n in labs]); ax.set_ylim(0, 1.05); ax.set_ylabel("score at final step (AP)")
ax.legend(frameon=False, loc="upper left", ncol=3, bbox_to_anchor=(0, 1.08))
ax.set_title("White number = gain from training. Shadow gains much more than 'dark pixels'.", loc="left", y=1.1, fontsize=12)
fig.tight_layout(); fig.savefig(OUT / "simple_3_final_scores.png", dpi=140, bbox_inches="tight")

# ---- 4: which layer ----
order = ["enc1_l1", "enc1_l2", "enc2_l1", "enc2_l2", "enc3_l1", "enc3_l2", "mid",
         "dec2_l1", "dec2_l2", "dec2_l3", "dec3_l1", "dec3_l2", "dec3_l3", "dec4_l1", "dec4_l2", "dec4_l3"]
v = [max(float(q["ap"]) for q in tr if q["layer"] == L and q["label"] == "shadow" and int(q["step"]) == 4) for L in order]
fig, ax = plt.subplots(figsize=(11, 4.8))
cols = [BLUE if x >= 0.68 else "#b9cfe9" for x in v]
ax.bar(range(len(order)), v, color=cols)
ax.set_xticks(range(len(order)), order, rotation=45, ha="right"); ax.set_ylim(0, 0.85)
ax.set_ylabel("shadow score at step 4 (AP)")
ax.text(0, 0.8, "encoder (compresses image)", color="#666"); ax.text(7, 0.8, "decoder (rebuilds image)", color="#666")
ax.axvline(6.5, color="#ccc", lw=1); ax.axvline(5.5, color="#ccc", lw=1)
ax.set_title("Which part of the network holds the shadow? Dark blue = best layers (middle of the decoder)", loc="left", fontsize=12)
fig.tight_layout(); fig.savefig(OUT / "simple_4_layers.png", dpi=140, bbox_inches="tight")

# ---- 1: the story, one image at a time ----
W = torch.load(P / "results/probes_v3_weights.pt", map_location="cpu", weights_only=True)
dec = Decoder("mps" if torch.backends.mps.is_available() else "cpu")
L = "dec3_l2"; TM = S / "testmasks/pass1/labels_v2/shadow/masks"
cases = [("00004_s4", "GOOD CASE"), ("00003_s1000003", "MEDIUM CASE"), ("00008_s1000008", "HARD CASE")]
fig, axs = plt.subplots(len(cases), 4, figsize=(15, 4.3 * len(cases)))
for i, (s, tag) in enumerate(cases):
    d = torch.load(S / f"mini/activations/{s}.pt", map_location="cpu", weights_only=True, mmap=True)
    st = list(d["steps"])
    final = np.asarray(Image.open(S / f"mini/images/{s}.png").convert("RGB"))
    grey = np.asarray(Image.fromarray(final).convert("L")) / 255
    mask = np.asarray(Image.open(TM / f"{s}.png").convert("L").resize(grey.shape[::-1])) / 255
    pr = W[(L, 0)]
    guess = apply_probe(d["acts"][L][st.index(0)], pr, pr["labels"].index("shadow"), grey.shape[0])
    axs[i, 0].imshow(dec(d["latents"][0], 0, len(st)))
    axs[i, 0].set_title("① what the model has at step 0\n(pure noise, nothing visible)", fontsize=12)
    axs[i, 1].imshow(grey, cmap="gray", vmin=-.4, vmax=1.5); axs[i, 1].imshow(guess > 0.5, cmap=ramp(BLUE), vmin=0, vmax=1)
    axs[i, 1].set_title("② probe's guess of the shadow\nfrom that step-0 noise", fontsize=12)
    axs[i, 2].imshow(final); axs[i, 2].set_title("③ the finished image\n(14 steps later)", fontsize=12)
    axs[i, 3].imshow(grey, cmap="gray", vmin=-.4, vmax=1.5); axs[i, 3].imshow(mask > 0.5, cmap=ramp(BLUE), vmin=0, vmax=1)
    axs[i, 3].set_title("④ the real shadow\n(answer key from shadow detector)", fontsize=12)
    axs[i, 0].text(-0.08, 0.5, tag, transform=axs[i, 0].transAxes, rotation=90, va="center", ha="right", fontsize=14, weight="bold")
    for ax in axs[i]: ax.axis("off")
fig.suptitle("Compare ② with ④: the model already 'knows' where the shadow goes while the image is still noise",
             fontsize=15, y=1.0)
fig.tight_layout(); fig.savefig(OUT / "simple_1_story.png", dpi=110, bbox_inches="tight")
print("done", [str(p.name) for p in OUT.iterdir()])
print("over time trained", [round(a, 2) for a in t]); print("random", [round(a, 2) for a in r], "prior", prior, "blind", blind)
print("final", vals); print("layers", dict(zip(order, [round(a, 2) for a in v])))
