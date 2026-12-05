"""
Prompt -> image with Stable Diffusion, using a hand-written denoising loop.

Why not just call StableDiffusionPipeline(prompt)?
    The pipeline hides the loop. For probing we need to know *which step* we are on
    every time the U-Net runs, so we can later save layer activations per step.
    This file writes the loop out explicitly and exposes two hook points:

      1. `self.current_step`  - set before every U-Net call. A forward hook registered
                               on any U-Net layer can read it to know the step index.
      2. `step_callback(...)` - called after every step with the current latents.

Defaults follow Paper 1 (Chen et al., "Beyond Surface Statistics"):
    Stable Diffusion v1.4, linear multi-step (LMS) scheduler, 15 steps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import torch
from PIL import Image
from diffusers import (
    AutoencoderKL,
    DDIMScheduler,
    LMSDiscreteScheduler,
    UNet2DConditionModel,
)
from transformers import CLIPTextModel, CLIPTokenizer

DEFAULT_MODEL = "CompVis/stable-diffusion-v1-4"

SCHEDULERS = {
    "lms": LMSDiscreteScheduler,   # used by Paper 1
    "ddim": DDIMScheduler,         # deterministic, also invertible (Paper 2)
}


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class GenerationResult:
    image: Image.Image
    prompt: str
    seed: int
    num_steps: int
    guidance_scale: float
    timesteps: list[int]
    init_latents: torch.Tensor          # x_T, pure noise (CPU)
    final_latents: torch.Tensor         # x_0 in latent space (CPU)
    meta: dict = field(default_factory=dict)


class SDGenerator:
    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        scheduler: str = "lms",
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        self.model_id = model_id
        self.device = device or pick_device()
        if self.device == "cuda":
            # Same seed -> same image across runs, so pass 2 (activations for kept images)
            # reproduces exactly the images we filtered in pass 1.
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        # fp16 is safe on CUDA; on MPS/CPU fp32 avoids black/NaN images.
        self.dtype = dtype or (torch.float16 if self.device == "cuda" else torch.float32)

        load = dict(torch_dtype=self.dtype)
        self.tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", **load)
        self.vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", **load)
        self.unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", **load)
        self.scheduler = SCHEDULERS[scheduler].from_pretrained(model_id, subfolder="scheduler")
        self.scheduler_name = scheduler

        for m in (self.text_encoder, self.vae, self.unet):
            m.to(self.device).eval().requires_grad_(False)

        self.vae_scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1)
        self.default_size = self.unet.config.sample_size * self.vae_scale_factor

        # Hook points: index of the denoising step currently running (None outside the loop)
        # and the (height, width) of the image being generated.
        self.current_step: Optional[int] = None
        self.current_hw: tuple[int, int] = (self.default_size, self.default_size)

    # ------------------------------------------------------------------ text
    @torch.no_grad()
    def encode_prompt(self, prompt: str, negative_prompt: str = "") -> torch.Tensor:
        """Returns [uncond, cond] embeddings stacked on the batch axis (for CFG)."""
        def embed(text: str) -> torch.Tensor:
            tokens = self.tokenizer(
                text,
                padding="max_length",
                max_length=self.tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            return self.text_encoder(tokens.input_ids.to(self.device))[0]

        return torch.cat([embed(negative_prompt), embed(prompt)])

    # ------------------------------------------------------------------ image
    @torch.no_grad()
    def decode_latents(self, latents: torch.Tensor) -> Image.Image:
        image = self.vae.decode(latents / self.vae.config.scaling_factor).sample
        image = (image / 2 + 0.5).clamp(0, 1)
        array = (image[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().astype("uint8")
        return Image.fromarray(array)

    # ------------------------------------------------------------------ main loop
    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        seed: int = 0,
        num_steps: int = 15,
        guidance_scale: float = 7.5,
        negative_prompt: str = "",
        height: Optional[int] = None,
        width: Optional[int] = None,
        step_callback: Optional[Callable[[int, int, torch.Tensor], None]] = None,
    ) -> GenerationResult:
        """
        step_callback(step_index, timestep, latents) runs after each denoising step.

        NOTE for future hooks: with classifier-free guidance the U-Net sees a batch
        of 2 -> index 0 is the unconditional ("") pass, index 1 is the prompt pass.
        """
        height = height or self.default_size
        width = width or self.default_size
        self.current_hw = (height, width)

        text_emb = self.encode_prompt(prompt, negative_prompt)

        # Seeded on CPU so the same seed gives the same noise on CUDA / MPS / CPU.
        gen = torch.Generator("cpu").manual_seed(seed)
        shape = (1, self.unet.config.in_channels, height // self.vae_scale_factor, width // self.vae_scale_factor)
        init_latents = torch.randn(shape, generator=gen, dtype=torch.float32)

        self.scheduler.set_timesteps(num_steps, device=self.device)
        latents = (init_latents * self.scheduler.init_noise_sigma).to(self.device, self.dtype)

        timesteps = self.scheduler.timesteps
        for i, t in enumerate(timesteps):
            self.current_step = i

            latent_in = torch.cat([latents] * 2)
            latent_in = self.scheduler.scale_model_input(latent_in, t)
            noise_pred = self.unet(latent_in, t, encoder_hidden_states=text_emb).sample

            noise_uncond, noise_cond = noise_pred.chunk(2)
            noise_pred = noise_uncond + guidance_scale * (noise_cond - noise_uncond)

            latents = self.scheduler.step(noise_pred, t, latents).prev_sample

            if step_callback is not None:
                step_callback(i, int(t), latents)

        self.current_step = None

        return GenerationResult(
            image=self.decode_latents(latents),
            prompt=prompt,
            seed=seed,
            num_steps=num_steps,
            guidance_scale=guidance_scale,
            timesteps=[int(t) for t in timesteps],
            init_latents=init_latents,
            final_latents=latents.float().cpu(),
            meta=dict(
                model_id=self.model_id,
                scheduler=self.scheduler_name,
                negative_prompt=negative_prompt,
                height=height,
                width=width,
                device=self.device,
                dtype=str(self.dtype),
            ),
        )
