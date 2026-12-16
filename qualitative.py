"""
Qualitative figure (task 4.3, like Paper 1 Fig. 1): what the trained probes "see" at each step,
next to what the pixels look like at that step.

    python qualitative.py --acts pass2/activations --images pass1/images \
        --weights results/probes_guided_weights.pt --probes-csv results/probes_guided.csv \
        --stems 00012_s12 00345_s1000345 --labels shadow cast object \
        --masks shadow=pass1/labels_v2/shadow cast=dataset_1000/pass1/labels_v2/cast_guided object=pass1/labels_v2/object \
        --out results/figs_guided/qualitative.png

For every image (a block of rows) and every chosen step (columns):
    row "pixels"    the noisy latent after that step, decoded by the VAE (what the image looks like then)
    row <label>     the probe's predicted probability map for that label, from the label's best layer
                    (picked from --probes-csv, U-Net layers only), drawn over a faded copy of the final image
Probabilities below --floor (default 0.25) are transparent. The last column shows the final image and the pseudo-label mask (the probe's training target).

Probes are applied exactly as in probe.py: standardise with the saved training mean/std, 1x1 linear map,
bilinear upsample to 128, sigmoid. Needs probe.py --save-probes output that includes mean/std.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from plot_probes import COLOR, NICE, INK, INK2

MODEL = "CompVis/stable-diffusion-v1-4"


def best_layers(probes_csv: str, labels: list[str]) -> dict[str, str]:
    best = {}
    for r in csv.DictReader(open(probes_csv)):
        if r["layer"] == "latent" or r["label"] not in labels:
            continue
        v = float(r["ap"])
        if v > best.get(r["label"], ("", -1))[1]:
            best[r["label"]] = (r["layer"], v)
    return {k: v[0] for k, v in best.items()}


def apply_probe(x: torch.Tensor, p: dict, j: int, res: int = 128) -> np.ndarray:
    """x [C,h,w] activations of one step -> [res,res] probability for label index j."""
    x = (x.float() - p["mean"].view(-1, 1, 1)) / p["std"].view(-1, 1, 1)
    logit = torch.einsum("c,chw->hw", p["weight"][j].float(), x) + p["bias"][j].float()
    logit = F.interpolate(logit[None, None], size=res, mode="bilinear", align_corners=False)[0, 0]
    return torch.sigmoid(logit).numpy()


def ramp(hex_color: str) -> LinearSegmentedColormap:
    """transparent -> label colour (sequential, one hue)."""
    rgb = matplotlib.colors.to_rgb(hex_color)
    return LinearSegmentedColormap.from_list("r", [(*rgb, 0.0), (*rgb, 0.85)])


class Decoder:
    """VAE decode of the noisy latent after step i, rescaled to unit variance like the U-Net input."""

    def __init__(self, device):
        from diffusers import AutoencoderKL, LMSDiscreteScheduler
        self.device = device
        self.vae = AutoencoderKL.from_pretrained(MODEL, subfolder="vae", torch_dtype=torch.float32)
        self.vae.to(device).eval().requires_grad_(False)
        self.sched = LMSDiscreteScheduler.from_pretrained(MODEL, subfolder="scheduler")

    @torch.no_grad()
    def __call__(self, latent: torch.Tensor, step: int, n_steps: int) -> np.ndarray:
        self.sched.set_timesteps(n_steps)
        sigma = float(self.sched.sigmas[step + 1])          # noise level left after this step
        z = latent.float()[None].to(self.device) / (sigma ** 2 + 1) ** 0.5
        img = self.vae.decode(z / self.vae.config.scaling_factor).sample
        return ((img[0] / 2 + 0.5).clamp(0, 1).permute(1, 2, 0).cpu().numpy())


def find_image(d: Path, stem: str) -> Path:
    for p in (d / f"{stem}.png", d / "images" / f"{stem}.png"):
        if p.exists():
            return p
    raise FileNotFoundError(f"{stem}.png not in {d}")


def find_mask(d: Path, stem: str) -> Path:
    for p in (d / "masks" / f"{stem}.png", d / f"{stem}.png"):
        if p.exists():
            return p
    raise FileNotFoundError(f"no mask for {stem} in {d}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--acts", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--weights", required=True, help="probe.py --save-probes file (with mean/std)")
    p.add_argument("--probes-csv", required=True, help="probes.csv, to pick each label's best layer")
    p.add_argument("--stems", nargs="+", required=True)
    p.add_argument("--labels", nargs="+", default=["shadow", "cast", "object"])
    p.add_argument("--layer", nargs="*", default=[], help="override, e.g. shadow=dec3_l2")
    p.add_argument("--masks", nargs="*", default=[], help="label=folder of pseudo-label masks (last column)")
    p.add_argument("--steps", nargs="+", type=int, default=[0, 1, 2, 4, 6, 9, 14])
    p.add_argument("--no-pixels", action="store_true", help="skip the decoded-latent row (no VAE needed)")
    p.add_argument("--floor", type=float, default=0.25,
                   help="probabilities below this are drawn transparent (probes are trained with pos_weight, "
                        "so background sits around 0.1-0.3); colour ramps from floor to 1")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    W = torch.load(args.weights, map_location="cpu", weights_only=True)
    layer_of = best_layers(args.probes_csv, args.labels)
    layer_of.update(dict(kv.split("=", 1) for kv in args.layer))
    masks = dict(kv.split("=", 1) for kv in args.masks)
    print("layers: " + ", ".join(f"{l}={layer_of[l]}" for l in args.labels))
    for lab in args.labels:
        k = (layer_of[lab], args.steps[0])
        if k not in W or "mean" not in W[k]:
            raise SystemExit(f"weights file has no probe (with mean/std) for {k}; re-run probe.py --save-probes")

    dec = None if args.no_pixels else Decoder(args.device)
    rows_per = len(args.labels) + (0 if args.no_pixels else 1)
    n_rows, n_cols = rows_per * len(args.stems), len(args.steps) + 1
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.55 * n_cols + 0.9, 1.55 * n_rows + 0.5),
                             gridspec_kw=dict(wspace=0.04, hspace=0.06))
    axes = np.atleast_2d(axes)

    for e, stem in enumerate(args.stems):
        d = torch.load(Path(args.acts) / f"{stem}.pt", map_location="cpu", weights_only=True, mmap=True)
        steps_saved = list(d["steps"])
        final = np.asarray(Image.open(find_image(Path(args.images), stem)).convert("RGB"), dtype=np.float32) / 255
        faded = 0.55 + 0.45 * final.mean(axis=2, keepdims=True).repeat(3, 2)     # light grey reference
        r0 = e * rows_per
        row_names = ([] if args.no_pixels else ["pixels"]) + args.labels
        for c, s in enumerate(args.steps):
            si = steps_saved.index(s)
            r = r0
            if not args.no_pixels:
                axes[r, c].imshow(dec(d["latents"][si], s, len(steps_saved)))
                r += 1
            for lab in args.labels:
                pr = W[(layer_of[lab], s)]
                prob = apply_probe(d["acts"][layer_of[lab]][si], pr, pr["labels"].index(lab))
                big = np.asarray(Image.fromarray((prob * 255).astype(np.uint8)).resize(final.shape[:2][::-1],
                                                                                    Image.BILINEAR)) / 255
                axes[r, c].imshow(faded)
                axes[r, c].imshow(big, cmap=ramp(COLOR[lab]), vmin=args.floor, vmax=1)
                r += 1
        # last column: final image, then each label's pseudo-label mask
        r = r0
        if not args.no_pixels:
            axes[r, -1].imshow(final)
            r += 1
        for lab in args.labels:
            axes[r, -1].imshow(faded)
            if lab in masks:
                m = np.asarray(Image.open(find_mask(Path(masks[lab]), stem)).convert("L"), dtype=np.float32) / 255
                m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize(final.shape[:2][::-1])) / 255
                axes[r, -1].imshow(m, cmap=ramp(COLOR[lab]), vmin=0, vmax=1)
            r += 1
        for k, name in enumerate(row_names):
            axes[r0 + k, 0].set_ylabel("image at step" if name == "pixels" else f"{NICE[name]}\nprobe ({layer_of[name]})",
                                       fontsize=7, color=INK, rotation=0, ha="right", va="center", labelpad=4)

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_visible(False)
    for c, s in enumerate(args.steps):
        axes[0, c].set_title(f"step {s}", fontsize=8, color=INK2)
    axes[0, -1].set_title("final / target", fontsize=8, color=INK2)
    fig.savefig(args.out, dpi=170, bbox_inches="tight")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
