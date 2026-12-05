"""
Salient-object masks with TRACER (Lee et al., AAAI 2022) — the object labeller Paper 1 used.

    python object_detect.py --ckpt weights/tracer_te7.pth --images outputs/images --out labels/object

Writes:
    <out>/masks/<name>.png    binary object mask (255 = object), same size as the image
    <out>/probs/<name>.npy    (optional, --save-probs) float16 saliency map
    <out>/object_stats.csv    name, object_fraction

TRACER code lives in third_party/TRACER (github.com/Karel911/TRACER). Its modules parse sys.argv
for their config at import time, so we hand them a fake argv. The ImageNet backbone download is
skipped: the TRACER checkpoint already contains every backbone weight.
"""

from __future__ import annotations

import argparse
import csv
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ARCH_SIZE = {"0": 320, "1": 320, "2": 352, "3": 384, "4": 448, "5": 512, "6": 576, "7": 640}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
THRESH = 0.5


def build_tracer(arch: str):
    """Import TRACER with its config forced to the given arch, without downloading backbone weights."""
    sys.path.insert(0, str(Path(__file__).parent / "third_party" / "TRACER"))
    saved = sys.argv
    sys.argv = ["tracer", "inference", "--arch", arch, "--img_size", str(ARCH_SIZE[arch])]
    try:
        from config import getConfig
        from model.EfficientNet import EfficientNet
        from model.TRACER import TRACER
        EfficientNet.from_pretrained = classmethod(
            lambda cls, name, advprop=False, **kw: cls.from_name(name))   # no ImageNet download
        cfg = getConfig()
    finally:
        sys.argv = saved
    return TRACER(cfg)


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(ckpt: str, arch: str, device: str):
    net = build_tracer(arch)
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    sd = {k.removeprefix("module."): v for k, v in sd.items()}
    net.load_state_dict(sd)
    print(f"TRACER TE-{arch} input={ARCH_SIZE[arch]} params={sum(p.numel() for p in net.parameters())/1e6:.2f}M")
    return net.to(device).eval()


@torch.no_grad()
def predict(net, img: Image.Image, size: int, device: str) -> np.ndarray:
    w, h = img.size
    x = np.asarray(img.convert("RGB").resize((size, size), Image.BILINEAR)).astype(np.float32) / 255
    x = (x - MEAN) / STD
    x = torch.from_numpy(x.astype(np.float32)).permute(2, 0, 1)[None].to(device)
    out, _, _ = net(x)
    out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)
    return out[0, 0].float().cpu().numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--arch", default="7")
    p.add_argument("--images", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--save-probs", action="store_true")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    device = args.device or pick_device()
    net = load_model(args.ckpt, args.arch, device)
    size = ARCH_SIZE[args.arch]

    out = Path(args.out)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    if args.save_probs:
        (out / "probs").mkdir(exist_ok=True)

    files = sorted(f for f in Path(args.images).iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg"))
    rows = []
    done = 0
    for k, f in enumerate(files, 1):
        mpath = out / "masks" / f"{f.stem}.png"
        if mpath.exists() and (not args.save_probs or (out / "probs" / f"{f.stem}.npy").exists()):
            mask = np.asarray(Image.open(mpath)) > 127       # resume: reuse finished mask
            done += 1
        else:
            prob = predict(net, Image.open(f), size, device)
            mask = prob > THRESH
            tmp = mpath.with_suffix(".tmp.png")
            Image.fromarray((mask * 255).astype(np.uint8)).save(tmp)
            tmp.replace(mpath)                                # never leave a half-written mask
            if args.save_probs:
                np.save(out / "probs" / f"{f.stem}.npy", prob.astype(np.float16))
        rows.append((f.stem, round(float(mask.mean()), 5)))
        if k % 50 == 0 or k == len(files):
            print(f"{k}/{len(files)}", flush=True)

    with (out / "object_stats.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "object_fraction"])
        w.writerows(rows)
    print(f"device={device} | {len(rows)} images ({done} reused from an earlier run) -> {out}")


if __name__ == "__main__":
    main()
