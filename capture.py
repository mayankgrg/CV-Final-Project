"""
Record U-Net activations at every denoising step.

Default layers = the 16 self-attention layers of SD v1 that Paper 1 probes:
    enc1_l1, enc1_l2, enc2_l1, enc2_l2, enc3_l1, enc3_l2,     (down_blocks 0-2)
    mid,                                                      (mid_block)
    dec2_l1..l3, dec3_l1..l3, dec4_l1..l3                     (up_blocks 1-3)
(Names follow Paper 1's figures: "Encoder 1 Layer 1" ... "Decoder 4 Layer 3".)

Usage
-----
    gen = SDGenerator()
    rec = ActivationRecorder(gen, pool=16)
    with rec:                                     # hooks on
        res = gen.generate("a dog on a beach", seed=0, step_callback=rec.record_latents)
    data = rec.pop()                              # hooks are off again
    data["acts"]["dec2_l1"].shape                 # [n_steps, C, H, W]
    data["latents"].shape                         # [n_steps, 4, 64, 64]

Size warning (fp16, all 16 layers, per image)
    pool=None (native 8..64 px): ~23 MB per step  -> ~350 MB for 15 steps
    pool=16:                     ~6 MB per step   -> ~95 MB for 15 steps
    pool=8:                      ~1.6 MB per step -> ~24 MB for 15 steps
Pick fewer steps and/or a smaller pool for 1000-image datasets.
Note: thin shadows can disappear below pool=16.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------- layer lookup
def sd_self_attention_layers(unet: nn.Module) -> dict[str, nn.Module]:
    """{paper-1-style name: self-attention module} for every transformer block."""
    layers = {}
    for path, module in unet.named_modules():
        m = re.fullmatch(r"(down_blocks|up_blocks)\.(\d+)\.attentions\.(\d+)", path)
        if m:
            kind, block, idx = m.group(1), int(m.group(2)), int(m.group(3))
            name = f"{'enc' if kind == 'down_blocks' else 'dec'}{block + 1}_l{idx + 1}"
        elif path == "mid_block.attentions.0":
            name = "mid"
        else:
            continue
        layers[name] = module.transformer_blocks[0].attn1
    # network order: encoder -> mid -> decoder (named_modules lists mid last)
    order = lambda n: (0, n) if n.startswith("enc") else (1, n) if n == "mid" else (2, n)
    return {n: layers[n] for n in sorted(layers, key=order)}


# --------------------------------------------------------------------- recorder
class ActivationRecorder:
    def __init__(
        self,
        gen,                                       # SDGenerator
        layers: Optional[dict[str, nn.Module]] = None,
        steps: Optional[Iterable[int]] = None,     # None = every step
        pool: Optional[int] = None,                # None = native resolution
        batch_index: int = 1,                      # 1 = prompt pass, 0 = "" pass (CFG)
        dtype: torch.dtype = torch.float16,
    ):
        self.gen = gen
        self.layers = layers if layers is not None else sd_self_attention_layers(gen.unet)
        self.steps = None if steps is None else set(steps)
        self.pool = pool
        self.batch_index = batch_index
        self.dtype = dtype
        self._handles = []
        self._reset()

    # ---- hooks on / off
    def __enter__(self):
        self._reset()
        for name, module in self.layers.items():
            self._handles.append(module.register_forward_hook(self._make_hook(name)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []

    def _reset(self):
        self._acts: dict[str, dict[int, torch.Tensor]] = {n: {} for n in self.layers}
        self._latents: dict[int, torch.Tensor] = {}

    def _want(self, step) -> bool:
        return step is not None and (self.steps is None or step in self.steps)

    def _make_hook(self, name: str):
        def hook(module, inputs, output):
            step = self.gen.current_step
            if not self._want(step):
                return  # returning None keeps the layer output unchanged
            x = output[0] if isinstance(output, tuple) else output
            x = x[self.batch_index]                          # [tokens, C]
            self._acts[name][step] = self._to_map(x)
            # no return value: a forward hook that returns something REPLACES the output
        return hook

    def _to_map(self, tokens: torch.Tensor) -> torch.Tensor:
        """[H*W, C] attention tokens -> [C, H, W] feature map (optionally pooled)."""
        n, c = tokens.shape
        lat_h, lat_w = self._latent_hw
        scale = math.sqrt(lat_h * lat_w / n)
        h, w = round(lat_h / scale), round(lat_w / scale)
        fmap = tokens.transpose(0, 1).reshape(c, h, w)
        if self.pool is not None and max(h, w) > self.pool:
            fmap = F.adaptive_avg_pool2d(fmap[None].float(), self.pool)[0]
        return fmap.to("cpu", self.dtype)

    @property
    def _latent_hw(self):
        h, w = self.gen.current_hw  # set by SDGenerator.generate()
        f = self.gen.vae_scale_factor
        return h // f, w // f

    # ---- pass this as step_callback to gen.generate
    def record_latents(self, step: int, timestep: int, latents: torch.Tensor):
        if self._want(step):
            self._latents[step] = latents[0].to("cpu", torch.float32)

    # ---- collect results
    def pop(self) -> dict:
        steps = sorted(next(iter(self._acts.values())).keys()) if self._acts else []
        out = dict(
            steps=steps,
            acts={n: torch.stack([d[s] for s in steps]) for n, d in self._acts.items() if d},
            latents=torch.stack([self._latents[s] for s in steps]) if self._latents else None,
        )
        self._reset()
        return out


# --------------------------------------------------------------------- loading for probes
def load_layer_step(act_dir: str | Path, layer: str, step: int) -> tuple[torch.Tensor, list[str]]:
    """
    Stack one (layer, step) across all saved images -> ([N, C, H, W], file stems).
    This is the input matrix for one probe.
    """
    files = sorted(Path(act_dir).glob("*.pt"))
    maps, stems = [], []
    for f in files:
        d = torch.load(f, map_location="cpu", weights_only=True)
        idx = d["steps"].index(step)
        maps.append(d["acts"][layer][idx])
        stems.append(f.stem)
    return torch.stack(maps), stems
