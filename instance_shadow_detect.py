"""Cache SSISv2 pairs for the original pilot or the full selected dataset."""
import argparse
import csv
import json
from pathlib import Path
import sys
import types

import numpy as np
from PIL import Image
import torch
from torchvision.ops import deform_conv2d

from guided_masks import build, sample, save_mask

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset_1000/pass1"
OUT = ROOT / "results/ssis_pilot"
VENDOR = ROOT / "third_party"
SSIS = VENDOR / "SSIS"
sys.path[:0] = [str(VENDOR / "ssis_deps"), str(VENDOR / "detectron2")]


class CpuModulatedConv(torch.nn.Conv2d):
    """Use TorchVision's CPU implementation of modulated deformable convolution."""
    def __init__(self, *args, deformable_groups=1, bias=True, **kwargs):
        assert deformable_groups == 1
        super().__init__(*args, bias=bias, **kwargs)

    def forward(self, x, offset, mask):
        return deform_conv2d(x, offset, self.weight, self.bias, self.stride,
                             self.padding, self.dilation, mask)


def load_model():
    import detectron2.layers as layers
    layers.ModulatedDeformConv = CpuModulatedConv
    # Import only SSIS inference modules. AdelaiDet's default initializer also
    # loads unrelated CUDA-only text recognition and ROI operators.
    for name in ("adet", "adet.layers", "adet.modeling", "adet.modeling.backbone"):
        package = types.ModuleType(name)
        package.__path__ = [str(SSIS.joinpath(*name.split(".")))]
        sys.modules[name] = package
    from adet.layers.deform_conv import DFConv2d
    from adet.layers.naive_group_norm import NaiveGroupNorm
    from adet.layers.ml_nms import ml_nms
    from adet.layers.iou_loss import IOULoss
    from adet.layers.conv_with_kaiming_uniform import conv_with_kaiming_uniform
    for operator in (DFConv2d, NaiveGroupNorm, ml_nms, IOULoss, conv_with_kaiming_uniform):
        setattr(sys.modules["adet.layers"], operator.__name__, operator)
    from adet.config import get_cfg
    from adet.modeling.backbone import bifpn
    from adet.modeling.fcos import FCOS
    from adet.modeling.ssis.condinst import CondInst
    cfg = get_cfg()
    cfg.merge_from_file(str(SSIS / "configs/SSIS/MS_R_101_BiFPN_SSISv2_demo.yaml"))
    cfg.MODEL.DEVICE = "cpu"
    cfg.MODEL.FCOS.INFERENCE_TH_TEST = 0.1
    model = CondInst(cfg)
    state = torch.load(ROOT / "weights/model_ssisv2_final.pth", map_location="cpu",
                       weights_only=True, mmap=True)["model"]
    missing, extra = model.load_state_dict(state, strict=False)
    print("Checkpoint differences:", missing[:10], extra[:10], flush=True)
    if set(missing) & set(dict(model.named_parameters())):
        raise ValueError("Missing learned parameters")
    return model.eval(), cfg


@torch.no_grad()
def predict(model, cfg, stem):
    image = Image.open(DATA / "images" / f"{stem}.png").convert("RGB")
    side = cfg.INPUT.MIN_SIZE_TEST
    assert image.size == (512, 512) and cfg.INPUT.FORMAT == "BGR"
    rgb = np.asarray(image.resize((side, side), Image.BILINEAR))
    tensor = torch.from_numpy(rgb[:, :, ::-1].copy()).permute(2, 0, 1).float()
    instances = model([{"image": tensor, "height": 512, "width": 512}])[0][0]["instances"]
    primary = np.asarray(Image.open(DATA / "labels_v2/object/masks" / f"{stem}.png")) > 127
    candidates = []
    if instances is not None:
        for pair in sorted(set(instances.pred_associations)):
            indices = [i for i, a in enumerate(instances.pred_associations) if a == pair]
            masks = {int(instances.pred_classes[i]): instances.pred_masks[i].numpy() > .5 for i in indices}
            if set(masks) != {0, 1}:
                continue
            obj, shadow = masks[0], masks[1]
            iou = (primary & obj).sum() / max(1, (primary | obj).sum())
            candidates.append((float(iou), obj, shadow))
    if not candidates:
        return 0, 0., np.zeros_like(primary), np.zeros_like(primary)
    iou, obj, shadow = max(candidates, key=lambda c: c[0])
    return len(candidates), iou, obj, shadow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="process all selected images")
    args = parser.parse_args()
    output = OUT
    if args.all:
        with (DATA.parent / "dataset_prompts.csv").open(newline="") as f:
            stems = sorted({row["image"] for row in csv.DictReader(f)})
        if len(stems) != 1000 or set(stems) != {p.stem for p in (DATA / "images").glob("*.png")}:
            raise ValueError("Expected 1,000 matching selected images and prompt records")
        output = DATA / "ssis_cache"
    else:
        stems = sample()
    torch.set_num_threads(4)
    for folder in ("object", "raw", "cast"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    model = None
    for index, stem in enumerate(stems, 1):
        dest = output / f"{stem}.json"
        if dest.exists() and all((output / k / f"{stem}.png").exists() for k in ("object", "raw", "cast")):
            continue
        if model is None:
            model, cfg = load_model()
        count, iou, obj, shadow = predict(model, cfg, stem)
        primary = np.asarray(Image.open(DATA / "labels_v2/object/masks" / f"{stem}.png")) > 127
        cast = shadow & ~primary
        status = "no pair" if not count else "no overlap" if not iou else "empty" if not cast.any() else "matched"
        if status != "matched":
            cast = np.zeros_like(primary)
        for folder, mask in (("object", obj), ("raw", shadow), ("cast", cast)):
            save_mask(mask, output / folder / f"{stem}.png")
        info = dict(stem=stem, pairs=count, iou=iou, status=status)
        temp = dest.with_suffix(".tmp")
        temp.write_text(json.dumps(info))
        temp.replace(dest)
        print(index, info, flush=True)
    if args.all:
        build()


if __name__ == "__main__":
    main()
