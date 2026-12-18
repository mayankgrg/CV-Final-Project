"""
Make the "partial images" of one generation: what the image looks like at each of
the 15 denoising steps.

Two pictures per step:
  noisy   = the latent after that step, decoded by the VAE (what is actually in the
            loop: still noisy at early steps)
  predict = the model's guess of the FINAL image at that step (the scheduler's
            pred_original_sample), usually much easier to read

Two ways to run it:

  1. Regenerate (same seed -> same image as the dataset; pixel-exact on the HPC GPU
     (fp16 CUDA), visually the same but not bit-identical on the Mac (fp32)):
       python step_images.py --prompt "a photo of a wooden crate on ..." --seed 1000001 --out steps/
       python step_images.py --prompts-csv dataset_prompts.csv --stems 00001_s1000001 00007_s1000007 --out steps/

  2. From a saved activation file (no U-Net run, only the VAE; noisy row only,
     because the predicted image was not saved):
       python step_images.py --from-pt pass2/activations/00001_s1000001.pt --out steps/

Writes <stem>_steps.png (a strip: row 1 noisy, row 2 predict) and, with --frames,
one PNG per step and picture.
"""
import argparse
import csv
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from sd_generator import SDGenerator


def strip(rows, labels, tile=192):
    """rows: list of lists of PIL images (one row per kind)."""
    n = max(len(r) for r in rows)
    pad_left = 70
    sheet = Image.new("RGB", (pad_left + n * tile, len(rows) * tile + 18), "white")
    d = ImageDraw.Draw(sheet)
    for c in range(n):
        d.text((pad_left + c * tile + 4, 2), f"step {c}", fill="black")
    for r, (row, lab) in enumerate(zip(rows, labels)):
        d.text((4, 18 + r * tile + tile // 2), lab, fill="black")
        for c, im in enumerate(row):
            sheet.paste(im.resize((tile, tile)), (pad_left + c * tile, 18 + r * tile))
    return sheet


@torch.no_grad()
def regenerate(gen, prompt, seed, steps):
    """Run the normal loop and also keep the scheduler's predicted final image."""
    preds, noisy = [], []
    original_step = gen.scheduler.step

    def step_and_keep(*args, **kwargs):
        out = original_step(*args, **kwargs)
        preds.append(out.pred_original_sample.clone())
        return out

    gen.scheduler.step = step_and_keep
    try:
        result = gen.generate(prompt, seed=seed, num_steps=steps,
                              step_callback=lambda i, t, lat: noisy.append(lat.clone()))
    finally:
        gen.scheduler.step = original_step
    return result.image, [gen.decode_latents(x) for x in noisy], [gen.decode_latents(x) for x in preds]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompt")
    p.add_argument("--seed", type=int)
    p.add_argument("--prompts-csv", help="dataset_prompts.csv (columns image, seed, prompt)")
    p.add_argument("--stems", nargs="*", help="image names like 00001_s1000001")
    p.add_argument("--from-pt", nargs="*", help="saved activation files (decode their latents)")
    p.add_argument("--steps", type=int, default=15)
    p.add_argument("--device")
    p.add_argument("--frames", action="store_true", help="also save one PNG per step")
    p.add_argument("--out", default="steps")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gen = SDGenerator(device=args.device)

    jobs = []  # (stem, prompt, seed)
    if args.prompt is not None:
        jobs.append((f"seed{args.seed}", args.prompt, args.seed))
    if args.prompts_csv and args.stems:
        rows = {Path(r["image"]).stem: r for r in csv.DictReader(open(args.prompts_csv))}
        for s in args.stems:
            r = rows[s]
            jobs.append((s, r["prompt"], int(r["seed"])))

    for stem, prompt, seed in jobs:
        final, noisy, preds = regenerate(gen, prompt, seed, args.steps)
        strip([noisy, preds], ["noisy", "predict"]).save(out / f"{stem}_steps.png")
        final.save(out / f"{stem}_final.png")
        if args.frames:
            for i, (a, b) in enumerate(zip(noisy, preds)):
                a.save(out / f"{stem}_noisy_{i:02d}.png")
                b.save(out / f"{stem}_predict_{i:02d}.png")
        print(f"{stem}: {out / (stem + '_steps.png')}")

    for f in args.from_pt or []:
        data = torch.load(f, map_location="cpu", weights_only=True)
        lat = data["latents"]  # [n_steps, 4, 64, 64] or dict step -> latent
        lat = [lat[k] for k in sorted(lat)] if isinstance(lat, dict) else list(lat)
        ims = [gen.decode_latents(x[None].to(gen.device, gen.dtype)) for x in lat]
        stem = Path(f).stem
        strip([ims], ["noisy"]).save(out / f"{stem}_steps.png")
        print(f"{stem}: {out / (stem + '_steps.png')}")


if __name__ == "__main__":
    main()
