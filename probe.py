"""
Linear probes on Stable Diffusion activations, one per (layer, denoising step)  — Paper 1 style.

    python probe.py --acts pass2/activations \
        --label shadow=pass1/labels_v2/shadow cast=dataset_1000/pass1/labels_v2/cast_guided object=pass1/labels_v2/object \
                dark=pass1/labels_v2/dark dark_ns=pass1/labels_v2/dark_nonshadow \
        --out results/probes_guided.csv

For every layer (16 self-attention layers + "latent", the noisy 4-channel latent itself) and
every saved step, a 1x1 linear map (C -> one logit per label) is fit on the activation map.
Logits are bilinearly upsampled to --res x --res and trained with per-pixel BCE against the
label masks (area-downsampled to the same size). All labels share one forward pass but have
independent weights, so this equals separate probes per label.

Split: by PROMPT (both seeds of a prompt go to the same side), 75 / 25, fixed seed.
Metrics on the test images, per label:
    dice, iou   mean over images, prediction thresholded at 0.5
    ap          average precision over all test pixels (threshold-free)
    base_ap     share of positive pixels = AP of a random guess
    prior_*     same metrics for the position prior (average training mask as the prediction)
--per-image DIR also writes each test image's AP and Dice (for bootstrap error bars, bootstrap.py).
Activations are read with torch.load(mmap=True) so only the current layer is pulled from disk.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

LAYERS = ["enc1_l1", "enc1_l2", "enc2_l1", "enc2_l2", "enc3_l1", "enc3_l2", "mid",
          "dec2_l1", "dec2_l2", "dec2_l3", "dec3_l1", "dec3_l2", "dec3_l3",
          "dec4_l1", "dec4_l2", "dec4_l3"]


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def prompt_of(stem: str) -> int:
    return int(stem.split("_s")[0])


def split_stems(stems: list[str], test_frac: float, seed: int) -> tuple[list[str], list[str]]:
    prompts = sorted({prompt_of(s) for s in stems})
    rng = random.Random(seed)
    rng.shuffle(prompts)
    test_p = set(prompts[:max(1, round(test_frac * len(prompts)))])
    return [s for s in stems if prompt_of(s) not in test_p], [s for s in stems if prompt_of(s) in test_p]


def find_mask(d: Path, stem: str) -> Path:
    for p in (d / "masks" / f"{stem}.png", d / f"{stem}.png"):
        if p.exists():
            return p
    raise FileNotFoundError(f"no mask for {stem} in {d}")


def load_labels(spec: dict[str, Path], stems: list[str], res: int) -> torch.Tensor:
    """[N, L, res, res] float in [0,1]: share of each low-res cell covered by the mask."""
    out = np.zeros((len(stems), len(spec), res, res), dtype=np.float32)
    for i, s in enumerate(stems):
        for j, d in enumerate(spec.values()):
            m = Image.open(find_mask(d, s)).convert("L").resize((res, res), Image.BOX)
            out[i, j] = np.asarray(m, dtype=np.float32) / 255
    return torch.from_numpy(out)


def load_layer(files: list[Path], layer: str) -> tuple[torch.Tensor, list[int], list[int]]:
    """[N, S, C, h, w] fp16 for one layer (or the latent), plus step indices and timesteps."""
    xs, steps, tsteps = [], None, None
    for f in files:
        d = torch.load(f, map_location="cpu", weights_only=True, mmap=True)
        x = d["latents"] if layer == "latent" else d["acts"][layer]
        xs.append(x.to(torch.float16).clone())
        if steps is None:
            steps, tsteps = list(d["steps"]), [int(t) for t in d.get("timesteps", d["steps"])]
    return torch.stack(xs), steps, tsteps


def average_precision(prob: torch.Tensor, target: torch.Tensor) -> float:
    """AP over pixels; target is binarised at 0.5."""
    y = (target.flatten() >= 0.5).float()
    if y.sum() == 0:
        return float("nan")
    order = torch.argsort(prob.flatten(), descending=True)
    y = y[order]
    tp = torch.cumsum(y, 0)
    precision = tp / torch.arange(1, len(y) + 1, device=y.device)
    return float((precision * y).sum() / y.sum())


def per_image_ap(prob: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """AP of each row: prob [N, P], tgt bool [N, P] -> [N]; NaN where a row has no positives."""
    order = torch.argsort(prob, dim=1, descending=True)
    y = torch.gather(tgt.float(), 1, order)
    precision = torch.cumsum(y, 1) / torch.arange(1, y.shape[1] + 1, device=y.device)
    npos = y.sum(1)
    ap = (precision * y).sum(1) / npos.clamp_min(1)
    return torch.where(npos > 0, ap, torch.full_like(ap, float("nan")))


def train_probe(xtr, ytr, xte, yte, res, device, epochs, lr, batch):
    """xtr [N,C,h,w] fp16 (cpu), ytr [N,L,res,res]. Returns per-label metric dicts."""
    C, L = xtr.shape[1], ytr.shape[1]
    # per-channel standardisation from the training set
    xf = xtr.float()
    mean = xf.mean(dim=(0, 2, 3), keepdim=True)
    std = xf.std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-4)
    del xf
    mean, std = mean.to(device), std.to(device)

    pos = ytr.mean(dim=(0, 2, 3)).clamp(1e-4, 1 - 1e-4)          # positive share per label
    pos_weight = ((1 - pos) / pos).to(device).view(1, L, 1, 1)

    probe = nn.Conv2d(C, L, 1).to(device)
    nn.init.zeros_(probe.weight)
    nn.init.constant_(probe.bias, 0.0)
    opt = torch.optim.Adam(probe.parameters(), lr=lr)

    xtr_d, ytr_d = xtr.to(device), ytr.to(device)
    n = xtr.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            x = (xtr_d[idx].float() - mean) / std
            logit = F.interpolate(probe(x), size=res, mode="bilinear", align_corners=False)
            loss = F.binary_cross_entropy_with_logits(logit, ytr_d[idx], pos_weight=pos_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    with torch.no_grad():
        probs = []
        for i in range(0, xte.shape[0], batch):
            x = (xte[i:i + batch].to(device).float() - mean) / std
            probs.append(torch.sigmoid(F.interpolate(probe(x), size=res, mode="bilinear", align_corners=False)))
        prob = torch.cat(probs)                                     # [Nte, L, res, res]
        y = yte.to(device)
        pred, tgt = prob >= 0.5, y >= 0.5
        inter = (pred & tgt).sum(dim=(2, 3)).float()
        psum, tsum = pred.sum(dim=(2, 3)).float(), tgt.sum(dim=(2, 3)).float()
        both_empty = (psum + tsum) == 0
        dice = torch.where(both_empty, torch.ones_like(inter), 2 * inter / (psum + tsum).clamp_min(1))
        union = psum + tsum - inter
        iou = torch.where(both_empty, torch.ones_like(inter), inter / union.clamp_min(1))
        out = []
        img_ap = torch.empty(prob.shape[0], L)
        for j in range(L):
            out.append(dict(dice=float(dice[:, j].mean()), iou=float(iou[:, j].mean()),
                            ap=average_precision(prob[:, j].cpu(), y[:, j].cpu()),
                            base_ap=float(tgt[:, j].float().mean())))
            img_ap[:, j] = per_image_ap(prob[:, j].flatten(1), tgt[:, j].flatten(1)).cpu()
    per_img = dict(ap=img_ap, dice=dice.cpu())                     # each [Nte, L]
    norm = dict(mean=mean.view(C).cpu(), std=std.view(C).cpu())     # needed to apply the probe later
    return out, probe.weight.detach().cpu().view(L, C), probe.bias.detach().cpu(), per_img, norm


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--acts", required=True, help="folder of <stem>.pt from generate.py --save-activations")
    p.add_argument("--label", nargs="+", required=True, help="name=folder (folder or folder/masks has <stem>.png)")
    p.add_argument("--out", required=True, help="CSV of metrics")
    p.add_argument("--layers", nargs="+", default=LAYERS + ["latent"])
    p.add_argument("--stems", default=None, help="optional file of stems to use (default: all .pt files)")
    p.add_argument("--res", type=int, default=128, help="label / prediction resolution")
    p.add_argument("--test-frac", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--save-probes", default=None,
                   help="optional .pt to store all probe weights + feature mean/std (to apply them later)")
    p.add_argument("--per-image", default=None,
                   help="optional folder: per-test-image AP and Dice, <layer>.csv.gz + prior.csv.gz (for bootstrap)")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    device = args.device or pick_device()
    torch.manual_seed(args.seed)
    spec = {}
    for item in args.label:
        name, d = item.split("=", 1)
        spec[name] = Path(d)

    act_dir = Path(args.acts)
    stems = sorted(f.stem for f in act_dir.glob("*.pt"))
    if args.stems:
        wanted = set(Path(args.stems).read_text().split())
        stems = [s for s in stems if s in wanted]
    train, test = split_stems(stems, args.test_frac, args.seed)
    print(f"{len(stems)} images | train {len(train)} / test {len(test)} (split by prompt) | "
          f"labels {list(spec)} | res {args.res} | device {device}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / f"{out.stem}_split.txt").write_text(
        "".join(f"train {s}\n" for s in train) + "".join(f"test {s}\n" for s in test))

    ytr, yte = load_labels(spec, train, args.res), load_labels(spec, test, args.res)
    print("positive share (train): " + ", ".join(f"{k}={v:.3f}" for k, v in zip(spec, ytr.mean(dim=(0, 2, 3)).tolist())),
          flush=True)
    # position-prior baseline: predict the average training mask for every test image.
    # A probe must beat this to show it knows about THIS image, not just where shadows usually are.
    prior_map = ytr.mean(dim=0)                                      # [L, res, res]
    prior = {}
    for j, name in enumerate(spec):
        pm = prior_map[j].expand_as(yte[:, j])
        pred, tgt = pm >= 0.5, yte[:, j] >= 0.5
        inter = (pred & tgt).sum(dim=(1, 2)).float()
        tot = pred.sum(dim=(1, 2)).float() + tgt.sum(dim=(1, 2)).float()
        dice = torch.where(tot == 0, torch.ones_like(inter), 2 * inter / tot.clamp_min(1))
        iou = torch.where(tot == 0, torch.ones_like(inter), inter / (tot - inter).clamp_min(1))
        prior[name] = dict(ap=average_precision(pm, yte[:, j]), dice=float(dice.mean()), iou=float(iou.mean()),
                           img_ap=per_image_ap(pm.flatten(1), tgt.flatten(1)), img_dice=dice)
    pi_dir = Path(args.per_image) if args.per_image else None
    if pi_dir:
        pi_dir.mkdir(parents=True, exist_ok=True)
        with gzip.open(pi_dir / "prior.csv.gz", "wt", newline="") as fh:
            pw = csv.writer(fh)
            pw.writerow(["label", "stem", "ap", "dice"])
            for name in spec:
                for k, s in enumerate(test):
                    pw.writerow([name, s, f"{prior[name]['img_ap'][k]:.4f}", f"{prior[name]['img_dice'][k]:.4f}"])
    print("position-prior AP: " + ", ".join(f"{k}={v['ap']:.3f}" for k, v in prior.items()), flush=True)

    # resume: layers already complete in the CSV (all steps x all labels) are skipped
    done_layers = set()
    if out.exists():
        old = list(csv.DictReader(out.open()))
        cnt = {}
        for r in old:
            cnt[r["layer"]] = cnt.get(r["layer"], 0) + 1
        per_layer = max(cnt.values()) if cnt else 0
        done_layers = {l for l, c in cnt.items() if c == per_layer and per_layer > 0}
        keep = [r for r in old if r["layer"] in done_layers]
        with out.open("w", newline="") as fh:                    # drop a half-finished layer
            dw = csv.DictWriter(fh, fieldnames=list(old[0].keys()) if old else [])
            if old:
                dw.writeheader()
                dw.writerows(keep)
        if done_layers:
            print(f"resuming: skipping finished layers {sorted(done_layers)}", flush=True)

    probes = {}
    with out.open("a", newline="") as fh:
        w = csv.writer(fh)
        if out.stat().st_size == 0:
            w.writerow(["layer", "step", "timestep", "label", "dice", "iou", "ap", "base_ap",
                        "prior_ap", "prior_dice", "prior_iou", "n_train", "n_test"])
        for layer in args.layers:
            if layer in done_layers:
                continue
            t0 = time.time()
            xtr_all, steps, tsteps = load_layer([act_dir / f"{s}.pt" for s in train], layer)
            xte_all, _, _ = load_layer([act_dir / f"{s}.pt" for s in test], layer)
            img_rows = []
            for si, (step, ts) in enumerate(zip(steps, tsteps)):
                res, wgt, bias, per_img, norm = train_probe(xtr_all[:, si], ytr, xte_all[:, si], yte, args.res,
                                                            device, args.epochs, args.lr, args.batch)
                for name, m in zip(spec, res):
                    w.writerow([layer, step, ts, name, f"{m['dice']:.4f}", f"{m['iou']:.4f}",
                                f"{m['ap']:.4f}", f"{m['base_ap']:.4f}", f"{prior[name]['ap']:.4f}",
                                f"{prior[name]['dice']:.4f}", f"{prior[name]['iou']:.4f}", len(train), len(test)])
                if pi_dir:
                    for j, name in enumerate(spec):
                        for k, s in enumerate(test):
                            img_rows.append([step, name, s, f"{per_img['ap'][k, j]:.4f}",
                                             f"{per_img['dice'][k, j]:.4f}"])
                if args.save_probes:
                    probes[(layer, step)] = dict(weight=wgt, bias=bias, labels=list(spec), **norm)
            if pi_dir:                               # written before the CSV flush, so resume stays consistent
                tmp = pi_dir / f"{layer}.csv.gz.tmp"
                with gzip.open(tmp, "wt", newline="") as gz:
                    gw = csv.writer(gz)
                    gw.writerow(["step", "label", "stem", "ap", "dice"])
                    gw.writerows(img_rows)
                tmp.rename(pi_dir / f"{layer}.csv.gz")
            fh.flush()
            shape = tuple(xtr_all.shape[2:])
            del xtr_all, xte_all
            print(f"{layer:8s} {shape} {len(steps)} steps  {time.time() - t0:.0f}s", flush=True)

    if args.save_probes:
        sp = Path(args.save_probes)
        if sp.exists():                       # resumed run: keep weights of layers saved earlier
            old = torch.load(sp, map_location="cpu", weights_only=True)
            old.update(probes)
            probes = old
        torch.save(probes, sp)
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
