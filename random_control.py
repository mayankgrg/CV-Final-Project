"""
Random-weights control (task 3.1, Paper 1's control): record the same 16 self-attention layers
from a RANDOMLY INITIALISED U-Net that sees exactly the inputs the trained U-Net saw.

    python random_control.py --run pass2 --out pass2_random              # random U-Net
    python random_control.py --run pass2 --out check --weights trained   # sanity check
    python probe.py --acts pass2_random/activations --label ...          # probes, unchanged

Inputs are rebuilt from what generate.py saved, so nothing is regenerated:
    step 0 input  = the seed's starting noise (torch.randn on CPU, same as SDGenerator)
    step i input  = the latent saved after step i-1
    scaled by the LMS rule  x / sqrt(sigma_i^2 + 1),  timestep t_i,  prompt embedding (cond only)
All 15 steps go through the U-Net as one batch.

--weights trained must reproduce the saved activations (checked with --compare): that proves the
inputs are rebuilt correctly, so any drop with --weights random is due to the weights alone.
A probe that does well on random features is reading the noise / prompt, not learned knowledge.

Output: <out>/activations/<stem>.pt in generate.py's format (steps, acts, latents, timesteps).
Random-network activations can be huge, so each layer is divided by one fixed constant (from the
first image) before fp16 storage; a linear probe with standardisation is unaffected by this.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from capture import sd_self_attention_layers
from sd_generator import SDGenerator


def build_inputs(gen: SDGenerator, seed: int, saved_latents: torch.Tensor, n_steps: int, size: int):
    """[S,4,h,w] U-Net inputs (already scaled) + [S] timesteps, matching SDGenerator.generate."""
    sch = gen.scheduler
    sch.set_timesteps(n_steps, device="cpu")
    g = torch.Generator("cpu").manual_seed(seed)
    f = gen.vae_scale_factor
    init = torch.randn((1, gen.unet.config.in_channels, size // f, size // f), generator=g, dtype=torch.float32)
    x0 = (init * sch.init_noise_sigma).to(gen.dtype).float()
    raw = torch.cat([x0, saved_latents[:-1].float()])                    # input of step i = output of i-1
    sig = sch.sigmas[:n_steps].float().view(-1, 1, 1, 1)
    scaled = raw / torch.sqrt(sig ** 2 + 1)                              # LMS scale_model_input
    return scaled, sch.timesteps[:n_steps].clone()


class Recorder:
    def __init__(self, layers: dict, pool: int | None):
        self.pool, self.acts, self.handles = pool, {}, []
        for name, m in layers.items():
            self.handles.append(m.register_forward_hook(self._hook(name)))

    def _hook(self, name):
        def hook(module, inputs, output):
            x = output[0] if isinstance(output, tuple) else output       # [S, tokens, C]
            s, n, c = x.shape
            h = w = int(round(n ** 0.5))
            fmap = x.transpose(1, 2).reshape(s, c, h, w).float()
            if self.pool is not None and h > self.pool:
                fmap = F.adaptive_avg_pool2d(fmap, self.pool)
            self.acts[name] = fmap.cpu()
            # returns None: the layer output is left unchanged
        return hook

    def close(self):
        for h in self.handles:
            h.remove()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="generate.py output with metadata.jsonl + activations/")
    p.add_argument("--out", required=True)
    p.add_argument("--weights", choices=["random", "trained"], default="random")
    p.add_argument("--seed", type=int, default=0, help="seed for the random initialisation")
    p.add_argument("--pool", type=int, default=16, help="must match pass 2 (--act-pool)")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--chunk", type=int, default=15, help="steps per U-Net forward pass (lower = less memory)")
    p.add_argument("--compare", action="store_true", help="report difference to the saved activations")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    gen = SDGenerator(device=args.device)
    if gen.scheduler_name != "lms":
        raise SystemExit("input rebuild assumes the LMS scheduler")
    if args.weights == "random":
        from diffusers import UNet2DConditionModel
        torch.manual_seed(args.seed)
        unet = UNet2DConditionModel.from_config(gen.unet.config).to(gen.device, torch.float32).eval()
        dtype = torch.float32                                   # random nets overflow fp16 easily
    else:
        unet, dtype = gen.unet, gen.dtype
    layers = sd_self_attention_layers(unet)
    rec = Recorder(layers, args.pool)

    run, out = Path(args.run), Path(args.out)
    (out / "activations").mkdir(parents=True, exist_ok=True)
    metas = [json.loads(l) for l in (run / "metadata.jsonl").read_text().splitlines() if l.strip()]
    metas = [m for m in metas if m.get("activations")][: args.limit]
    print(f"weights={args.weights} device={gen.device} | {len(metas)} images -> {out}", flush=True)

    scale, worst = {}, {}
    t0 = time.time()
    for k, m in enumerate(metas, 1):
        stem = Path(m["file"]).stem
        dst = out / "activations" / f"{stem}.pt"
        if dst.exists() and not args.compare:
            continue
        saved = torch.load(run / m["activations"], map_location="cpu", weights_only=True, mmap=True)
        n = len(saved["steps"])
        x, ts = build_inputs(gen, m["seed"], saved["latents"], n, m.get("height", 512))
        parts = {}
        with torch.no_grad():
            emb = gen.encode_prompt(m["prompt"])[1:2].to(gen.device, dtype)
            for i in range(0, n, args.chunk):                   # a few steps per forward pass
                xs, tc = x[i:i + args.chunk], ts[i:i + args.chunk]
                unet(xs.to(gen.device, dtype), tc.to(gen.device),
                     encoder_hidden_states=emb.expand(len(xs), -1, -1))
                for name, a in rec.acts.items():
                    parts.setdefault(name, []).append(a)
        acts = {}
        for name, a in ((nm, torch.cat(ps)) for nm, ps in parts.items()):
            if not torch.isfinite(a).all():
                raise SystemExit(f"non-finite activations in {name} for {stem}")
            if args.weights == "random":
                if name not in scale:                            # one fixed constant per layer
                    scale[name] = max(float(a.abs().max()) / 1000.0, 1.0)
                a = a / scale[name]
            acts[name] = a.to(torch.float16)
            if args.compare:
                ref = saved["acts"][name].float()
                rel = float((acts[name].float() - ref).norm() / ref.norm().clamp_min(1e-8))
                worst[name] = max(worst.get(name, 0.0), rel)
        data = dict(steps=list(saved["steps"]), acts=acts, latents=saved["latents"].clone(),
                    timesteps=list(saved.get("timesteps", saved["steps"])), weights=args.weights,
                    layer_scale=scale if args.weights == "random" else None)
        tmp = dst.with_suffix(".pt.tmp")
        torch.save(data, tmp)
        tmp.replace(dst)
        if k % 50 == 0 or k == len(metas):
            print(f"[{k}/{len(metas)}] {time.time() - t0:.0f}s", flush=True)
    rec.close()
    if args.compare:
        print("relative difference to saved activations (worst image), per layer:")
        for name, v in worst.items():
            print(f"  {name:8s} {v:.2e}")
    print("done")


if __name__ == "__main__":
    main()
