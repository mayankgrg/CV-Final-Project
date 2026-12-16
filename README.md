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
| 4. Whole-image SILT, remove object pixels, recompute dark controls | `hpc/relabel.sbatch` | `pass1/labels_v2/` |
| 5. Pass 2: regenerate kept images with activations (pixel-identical, `compare_images.py`) | `generate.py --only-stems keep.txt --save-activations --act-pool 16` | 1000 × 15 steps × 16 layers |
| 6. SSISv2-guided cast masks on the original 1,000 selected images | `instance_shadow_detect.py --all`, `guided_masks.py` | `dataset_1000/pass1/labels_v2/cast_guided/` |
| 7. Probes per (layer, step, label) | `probe.py`, `hpc/probe.sbatch` | `results/probes_guided.csv` |
| 8. Random-weights U-Net control | `random_control.py`, `hpc/random_control.sbatch` | `results/probes_random_guided.csv` |
| 9. Figures | `plot_probes.py` | `results/figs_guided/` |

## Guided cast targets

Open [the offline comparison](results/ssis_pilot/review.html) locally after cloning.
It embeds 50 held-out examples. Column C is the guided target. Browser ratings stay local.
Git includes the 1,000 binary PNGs and [their manifest](dataset_1000/pass1/labels_v2/cast_guided.csv).
The full RGB dataset, base labels, weights and activations live separately.

SSISv2 pairs objects with shadows. We select the pair with the highest nonzero
object IoU against TRACER, remove TRACER pixels from the paired shadow, then
add the single 8-connected region of cleaned SILT with the most shared pixels.
No overlap with SILT keeps the seed alone. Missing pairs, zero object overlap or
empty seeds fall back to the original proximity mask. The manifest records the
method for every image. The target is an automatic estimate. Nearby shade
connected to a real shadow can still cause overexpansion.

### Run probes with existing activations

On HPC, place this checkout at `/scratch/$USER/cv_project/code`. The jobs use
the checkout's guided PNGs for `cast` and the existing sibling directory
`../pass1/labels_v2` for `shadow`, `object`, `dark` and `dark_nonshadow`.
They check the PNG hashes and IDs against `../pass2/activations` before training.

```bash
sbatch hpc/probe.sbatch --per-image "/scratch/$USER/cv_project/results/per_image_guided"
# Optional matched random-weight control
sbatch hpc/random_control.sbatch
```

Use `LABELS` to override the four base labels. To reproduce the prior proximity
experiment, explicitly set `CAST_DIR=/scratch/$USER/cv_project/pass1/labels_v2/cast`
and a distinct `TAG`. Existing v3 scores describe the proximity masks. For
`size_check.py`, use `--stats dataset_1000/pass1/labels_v2/cast_guided.csv`.

### Regenerate masks only if needed

Use the selected dataset layout under `dataset_1000/` with `dataset_prompts.csv`,
`pass1/keep.txt`, `pass1/images/` and the original `pass1/labels_v2/` folders.
For CPU inference, use the project environment with matching torch/torchvision
and the [official SSISv2 checkpoint](https://drive.google.com/drive/folders/1MKxyq3R6AUeyLai9i9XWzG2C_n5f0ppP)
at `weights/model_ssisv2_final.pth`. The pilot used Python 3.12 and the following sources:

```bash
git clone https://github.com/stevewongv/SSIS.git third_party/SSIS
git -C third_party/SSIS checkout 9a1cac23d86fe4c78c4be13b9f66c503798127aa
git clone https://github.com/facebookresearch/detectron2.git third_party/detectron2
git -C third_party/detectron2 checkout 120de07ce38535a4ad7de8b0d88112a6d4f693c5
.venv/bin/pip install torchvision fvcore iopath yacs termcolor tabulate opencv-python-headless pycocotools hydra-core cloudpickle kornia
.venv/bin/python instance_shadow_detect.py --all
.venv/bin/python review_masks.py
```

The full run resumes from `pass1/ssis_cache/`. Use a fresh cache if images,
TRACER masks or model weights change. To rerun only fusion, run
`.venv/bin/python guided_masks.py`. For a pilot-only rebuild, omit `--all`
and run `review_masks.py` after inference.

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
