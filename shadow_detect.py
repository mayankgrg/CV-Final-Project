"""
Run the SILT shadow detector (Yang et al., ICCV 2023) on a folder of images.

    python shadow_detect.py --ckpt weights/silt_pvt_b5_sbu.pth --images outputs/images --out labels/shadow

Writes:
    <out>/masks/<name>.png    binary shadow mask (255 = shadow), same size as the image
    <out>/probs/<name>.npy    (optional, --save-probs) float16 shadow probability map
    <out>/shadow_stats.csv    name, shadow_fraction (share of pixels marked shadow)

Inference follows SILT's own infer.py / configs/inference_config.yaml:
resize to 512, whole image + 2x2 crops, combine, threshold 0.7.
--no-crop skips the 2x2 crops (whole image only). On our SD images the crop pass mostly adds
railings, window frames and texture fragments (18% of the mask; results/handcheck/diagnosis).
SILT code lives in third_party/SILT (cloned from github.com/Cralence/SILT).
"""

from __future__ import annotations

import argparse
import csv
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")   # timm deprecation / registry-overwrite noise from SILT's backbones

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent / "third_party" / "SILT"))
from model.network import Network  # noqa: E402

RES, THRESH, CROP, FILTER = 512, 0.7, 2, 0.1   # SILT inference_config.yaml


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _allow_silt_config_types():
    """The official SILT checkpoint stores its training config as an OmegaConf DictConfig.
    These are the only non-tensor types it contains (checked with
    torch.serialization.get_unsafe_globals_in_checkpoint), so allow exactly these and keep
    the safe weights_only loader."""
    import collections
    import typing
    from omegaconf import DictConfig
    from omegaconf.base import ContainerMetadata, Metadata
    from omegaconf.nodes import AnyNode
    torch.serialization.add_safe_globals(
        [DictConfig, ContainerMetadata, Metadata, AnyNode, collections.defaultdict, dict, typing.Any])


def load_model(ckpt_path: str, device: str, trust: bool) -> Network:
    _allow_silt_config_types()
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception as e:
        if not trust:
            raise SystemExit(
                f"Checkpoint needs full unpickling ({type(e).__name__}). It runs Python code from the file, "
                "so only do this for the official SILT checkpoint: rerun with --trust-checkpoint.")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["configs"]["training_config"]
    net = Network(input_resolution=cfg["data"]["resolution"], backbone=cfg["backbone"])
    net.load_state_dict(ckpt["state_dict"])
    print(f"SILT backbone={cfg['backbone']} input={cfg['data']['resolution']}")
    return net.to(device).eval()


@torch.no_grad()
def predict(net: Network, img: Image.Image, device: str, crop: bool = True) -> np.ndarray:
    """Shadow probability map [H, W] in [0, 1] at the image's own size (SILT crop TTA unless crop=False)."""
    w, h = img.size
    x = torch.from_numpy(np.asarray(img.convert("RGB").resize((RES, RES), Image.BILINEAR))).float() / 255
    x = x.permute(2, 0, 1)[None].to(device)                              # [1,3,512,512]
    if not crop:
        prob = F.interpolate(net(x), size=(h, w), mode="bilinear", align_corners=False)
        return prob[0, 0].float().cpu().numpy()

    L = RES // CROP
    crops = [F.interpolate(x[:, :, i*L:(i+1)*L, j*L:(j+1)*L], size=RES, mode="bilinear", align_corners=False)
             for i in range(CROP) for j in range(CROP)]
    out = net(torch.cat(crops + [x]))                                      # [5,1,512,512]
    glob = out[-1:]
    local = torch.zeros_like(glob)
    small = F.interpolate(out[:-1], size=L, mode="bilinear", align_corners=False)
    for i in range(CROP):
        for j in range(CROP):
            local[:, :, i*L:(i+1)*L, j*L:(j+1)*L] = small[i*CROP + j]
    prob = torch.maximum(glob, local * (glob > FILTER))
    prob = F.interpolate(prob, size=(h, w), mode="bilinear", align_corners=False)
    return prob[0, 0].float().cpu().numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--images", required=True, help="folder of .png/.jpg")
    p.add_argument("--out", required=True)
    p.add_argument("--save-probs", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--no-crop", action="store_true", help="whole image only, no 2x2 crop pass")
    p.add_argument("--trust-checkpoint", action="store_true",
                   help="allow full unpickling (needed if the checkpoint stores config objects)")
    args = p.parse_args()

    device = args.device or pick_device()
    net = load_model(args.ckpt, device, args.trust_checkpoint)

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
            prob = predict(net, Image.open(f), device, crop=not args.no_crop)
            mask = prob > THRESH
            tmp = mpath.with_suffix(".tmp.png")
            Image.fromarray((mask * 255).astype(np.uint8)).save(tmp)
            tmp.replace(mpath)                                # never leave a half-written mask
            if args.save_probs:
                np.save(out / "probs" / f"{f.stem}.npy", prob.astype(np.float16))
        rows.append((f.stem, round(float(mask.mean()), 5)))
        if k % 50 == 0 or k == len(files):
            print(f"{k}/{len(files)}", flush=True)

    with (out / "shadow_stats.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "shadow_fraction"])
        w.writerows(rows)
    print(f"device={device} | {len(rows)} images ({done} reused from an earlier run) -> {out}")


if __name__ == "__main__":
    main()
