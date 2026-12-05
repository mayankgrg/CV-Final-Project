"""
Generate images from prompts.

Examples
--------
One prompt:
    python generate.py --prompt "a dog on a sunny beach, long shadow"

Many prompts (one per line), 3 seeds each:
    python generate.py --prompts-file prompts.txt --seeds 0 1 2

Also save U-Net activations (16 self-attention layers, pooled to 16x16, steps 0-4 and 14):
    python generate.py --prompts-file prompts.txt --save-activations --act-pool 16 --act-steps 0 1 2 3 4 14

Output (in --out-dir, default outputs/):
    images/00000_s0.png ...
    activations/00000_s0.pt   (with --save-activations) dict: steps, timesteps, acts{layer: [n_steps,C,H,W]}, latents
    metadata.jsonl            one JSON line per image (prompt, seed, steps, timesteps, ...)

Resuming: an image counts as done once its metadata line is written (that happens last).
Re-running the same command (e.g. after a Slurm requeue) skips finished images.
"""

from __future__ import annotations

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from capture import ActivationRecorder, sd_self_attention_layers
from sd_generator import DEFAULT_MODEL, SCHEDULERS, SDGenerator


def read_prompts(args) -> list[str]:
    if args.prompt:
        return [args.prompt]
    lines = Path(args.prompts_file).read_text().splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]


def finished_stems(meta_path: Path) -> set[str]:
    """Stems that already have a complete metadata line (ignores a half-written last line)."""
    done = set()
    if meta_path.exists():
        for line in meta_path.read_text().splitlines():
            try:
                done.add(Path(json.loads(line)["file"]).stem)
            except (json.JSONDecodeError, KeyError):
                pass
    return done


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--prompt", type=str)
    src.add_argument("--prompts-file", type=str)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--unique-seeds", action="store_true",
                   help="different noise per image: seed = first --seeds value + prompt index (+ 1,000,000 per extra seed)")
    p.add_argument("--seeds-per-prompt", type=int, default=1,
                   help="with --unique-seeds: images per prompt (seeds base+i, base+i+1e6, base+i+2e6, ...)")
    p.add_argument("--only-stems", type=str, default=None,
                   help="file with stems like 00012_s12 (one per line): generate exactly these (prompt index, seed) "
                        "pairs, e.g. pass 2 = activations for the images kept after filtering")
    p.add_argument("--steps", type=int, default=15)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--negative-prompt", type=str, default="")
    p.add_argument("--size", type=int, default=None, help="image side in px (default: model native, 512 for SD v1)")
    p.add_argument("--scheduler", choices=list(SCHEDULERS), default="lms")
    p.add_argument("--model", type=str, default=DEFAULT_MODEL)
    p.add_argument("--device", type=str, default=None, help="cuda / mps / cpu (default: auto)")
    p.add_argument("--out-dir", type=str, default="outputs")
    # activation capture
    p.add_argument("--save-activations", action="store_true")
    p.add_argument("--act-steps", type=int, nargs="+", default=None, help="step indices to keep (default: all)")
    p.add_argument("--act-pool", type=int, default=None, help="pool maps to NxN (default: native resolution)")
    p.add_argument("--act-layers", type=str, nargs="+", default=None, help="layer names, e.g. mid dec2_l1 (default: all 16)")
    args = p.parse_args()

    out = Path(args.out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    meta_path = out / "metadata.jsonl"

    prompts = read_prompts(args)
    print(f"Loading {args.model} ...")
    gen = SDGenerator(args.model, scheduler=args.scheduler, device=args.device)
    only = None
    if args.only_stems:
        only = {}
        for ln in Path(args.only_stems).read_text().split():
            pi, seed = ln.strip().removesuffix(".png").split("_s")
            only.setdefault(int(pi), []).append(int(seed))
    print(f"device={gen.device} dtype={gen.dtype} | {len(prompts)} prompt(s), "
          + (f"{sum(map(len, only.values()))} listed image(s)" if only is not None
             else f"{args.seeds_per_prompt} unique seed(s) each" if args.unique_seeds
             else f"{len(args.seeds)} seed(s) each"))

    rec = None
    if args.save_activations:
        (out / "activations").mkdir(exist_ok=True)
        layers = sd_self_attention_layers(gen.unet)
        if args.act_layers:
            layers = {n: layers[n] for n in args.act_layers}
        rec = ActivationRecorder(gen, layers=layers, steps=args.act_steps, pool=args.act_pool)
        print(f"capturing {len(layers)} layers: {', '.join(layers)}")

    def seeds_for(pi: int) -> list[int]:
        if only is not None:
            return only.get(pi, [])
        if args.unique_seeds:
            return [args.seeds[0] + pi + k * 1_000_000 for k in range(args.seeds_per_prompt)]
        return args.seeds

    done = finished_stems(meta_path)
    total = sum(len(seeds_for(pi)) for pi in range(len(prompts)))
    if done:
        print(f"resuming: {len(done)} image(s) already finished, skipping them")

    # drop a half-written last line (job killed mid-write) so the file stays valid JSONL
    if meta_path.exists():
        text = meta_path.read_text()
        if text and not text.endswith("\n"):
            meta_path.write_text(text[: text.rfind("\n") + 1])

    with meta_path.open("a") as f:
        for pi, prompt in enumerate(prompts):
            for seed in seeds_for(pi):
                if f"{pi:05d}_s{seed}" in done:
                    continue
                t0 = time.time()
                with rec if rec else nullcontext():
                    res = gen.generate(
                        prompt,
                        seed=seed,
                        num_steps=args.steps,
                        guidance_scale=args.guidance,
                        negative_prompt=args.negative_prompt,
                        height=args.size,
                        width=args.size,
                        step_callback=rec.record_latents if rec else None,
                    )
                stem = f"{pi:05d}_s{seed}"
                name = f"{stem}.png"
                # files first, metadata line last (= the "done" marker)
                if rec:
                    data = rec.pop()
                    data["timesteps"] = [res.timesteps[s] for s in data["steps"]]
                    tmp = out / "activations" / f"{stem}.pt.tmp"
                    torch.save(data, tmp)
                    tmp.replace(out / "activations" / f"{stem}.pt")
                res.image.save(out / "images" / name)
                f.write(json.dumps(dict(
                    file=f"images/{name}",
                    activations=f"activations/{stem}.pt" if rec else None,
                    prompt_index=pi,
                    prompt=prompt,
                    seed=seed,
                    steps=res.num_steps,
                    guidance=res.guidance_scale,
                    timesteps=res.timesteps,
                    **res.meta,
                )) + "\n")
                f.flush()
                done.add(stem)
                print(f"[{len(done)}/{total}] prompt {pi} seed={seed} {time.time() - t0:.1f}s -> {name}", flush=True)


if __name__ == "__main__":
    main()
