# Where does Stable Diffusion plan the shadow?

Linear probes (as in *Beyond Surface Statistics*, Chen et al.) on the 16 self-attention layers of
Stable Diffusion v1.4, at every one of 15 denoising steps, to find **when and where** the model
represents shadows, compared with the object that casts them. Prompts never mention shadows.
Progress, results so far and open tasks: **[PROJECT_STATUS.md](PROJECT_STATUS.md)**. HPC notes: [HPC.md](HPC.md).

## Pipeline
| Step | Script | Output |
|---|---|---|
| 1. Prompts (object × hard-surface scene × direct sun) | `make_prompts.py` | `prompts_v2_all.txt` (1320) |
| 2. Pass 1: generate 2 seeds per prompt, images only | `generate.py`, `hpc/generate.sbatch` | 2640 images |
| 3. Labels: shadow (SILT), object (TRACER), cast-shadow score, keep top 1000 | `shadow_detect.py`, `object_detect.py`, `shadow_score.py`, `hpc/label.sbatch` / `label_run.sh` | masks + `keep.txt` |
| 4. Dark-pixel control labels | `dark_labels.py` | `dark/`, `dark_nonshadow/` masks |
| 5. Pass 2: regenerate kept images with activations (pixel-identical, `compare_images.py`) | `generate.py --only-stems keep.txt --save-activations --act-pool 16` | 1000 × 15 steps × 16 layers |
| 6. Probes per (layer, step, label) | `probe.py`, `hpc/probe.sbatch` | `results/probes.csv` |
| 7. Random-weights U-Net control | `random_control.py`, `hpc/random_control.sbatch` | `results/probes_random.csv` |
| 8. Figures | `plot_probes.py` | `results/figs/` |

Large data (images, masks, activations, weights) is not in git; it lives on HPC `/scratch`.

## Setup
```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
./setup_third_party.sh        # clones SILT + TRACER, patches TRACER for CPU/MPS, downloads detector weights
```
The first generation run downloads about 4 GB of Stable Diffusion weights to `~/.cache/huggingface`.

## Run
```bash
.venv/bin/python generate.py --prompt "a dog on a sunny beach, long shadow"
.venv/bin/python generate.py --prompts-file prompts.txt --seeds 0 1 2
```
Images go to `outputs/images/`, one JSON line per image to `outputs/metadata.jsonl`.

Useful flags: `--steps`, `--guidance`, `--scheduler lms|ddim`, `--size`, `--device cuda|mps|cpu`.

## Files
- `sd_generator.py` — `SDGenerator` class: loads the model parts, encodes the prompt, runs the loop, decodes the image.
- `capture.py` — `ActivationRecorder`: saves U-Net activations per layer per step; `load_layer_step` builds probe inputs.
- `generate.py` — command-line wrapper that saves images, metadata and (optionally) activations.
- `prompts.txt` — example prompts.

## Saving activations
```bash
# all 16 self-attention layers, all 15 steps, native resolution (~350 MB / image)
.venv/bin/python generate.py --prompts-file prompts.txt --save-activations

# dataset-friendly: pooled to 16x16, only some steps (~24 MB / image)
.venv/bin/python generate.py --prompts-file prompts.txt --save-activations --act-pool 16 --act-steps 0 2 4 14
```
Each image gets `outputs/activations/<stem>.pt`:
```
steps      [0, 2, 4, 14]               step indices kept
timesteps  [999, 856, 713, 0]          matching scheduler timesteps
acts       {layer: [n_steps, C, H, W]} fp16, layers named like Paper 1:
           enc1_l1 enc1_l2 (320ch, 64px)  enc2_l1 enc2_l2 (640ch, 32px)  enc3_l1 enc3_l2 (1280ch, 16px)
           mid (1280ch, 8px)
           dec2_l1..l3 (1280ch, 16px)  dec3_l1..l3 (640ch, 32px)  dec4_l1..l3 (320ch, 64px)
latents    [n_steps, 4, 64, 64]        latent after each step (decode with gen.decode_latents for baselines)
```
Activations are the self-attention (`attn1`) outputs of the prompt pass (batch index 1).
Pooling to 16 shrinks the 32/64 px layers; thin shadows may vanish, so keep native size for those if you can.

For probing, stack one (layer, step) across all images:
```python
from capture import load_layer_step
X, stems = load_layer_step("outputs/activations", "dec2_l1", 4)   # X: [N, C, H, W]
```

## Using the recorder from Python
```python
from sd_generator import SDGenerator
from capture import ActivationRecorder
gen = SDGenerator()
rec = ActivationRecorder(gen, pool=16, steps=[0, 2, 4, 14])
with rec:
    res = gen.generate("a dog on a sunny beach", seed=0, step_callback=rec.record_latents)
data = rec.pop()      # {"steps", "acts", "latents"}
```

## Hook points (if you write your own hooks)
- `gen.current_step` is set before every U-Net call. A forward hook on any layer can read it.
- `gen.generate(..., step_callback=fn)` calls `fn(step_index, timestep, latents)` after every step.
- With guidance on, the U-Net batch is `[unconditional, prompt]`. Use index 1 for the prompt pass.

```python
from sd_generator import SDGenerator
gen = SDGenerator()
saved = {}
layer = gen.unet.up_blocks[1].attentions[0]           # any module

def save_activation(module, inputs, output):
    # output[0] = output tensor, [1] = the prompt pass (batch index 0 is the "" pass)
    saved[gen.current_step] = output[0][1].cpu()
    # IMPORTANT: return nothing. A forward hook that returns a value REPLACES the layer output.

handle = layer.register_forward_hook(save_activation)
res = gen.generate("a dog on a sunny beach", seed=0)
handle.remove()
```
