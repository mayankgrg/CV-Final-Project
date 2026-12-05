# Running on NYU HPC Cloud Bursting

Account `csci_ga_2271-2026fa`, 300 GPU hours each. Everything lives in `/scratch/<NetID>/cv_project/`:

```
/scratch/<NetID>/cv_project/
├── code/                       ← you upload this (the .py files, prompts.txt, hpc/)
├── miniforge3/                 ← Python + packages (made by setup_env_direct.sh)
├── env.sh                      ← `source` this to use that Python
├── hf_cache/                   ← Stable Diffusion weights (downloaded during setup)
├── outputs/                    ← images/, activations/, metadata.jsonl
└── logs/                       ← Slurm logs
```

## 1. Connect
- Turn on the **NYU VPN** if you are off campus.
- Open https://ood.burst.hpc.nyu.edu/ (use a private window if login acts up).

## 2. Upload the code
In OOD: **Files → Home Directory**, then go to `/scratch/<NetID>/` (type it in the path bar).
Create `cv_project/code/` and upload:
```
sd_generator.py  capture.py  generate.py  prompts.txt  requirements.txt  hpc/
```
Do **not** upload `.venv/` or `outputs/` (Mac-only / not needed).

## 3. Open a terminal (via Code Server)
There is no plain shell app; use **Interactive Apps → Code Server** (VS Code in the browser).
The session already runs on a compute node, so you do **not** need `srun`.

| Field | Setup session (step 4) | Test session (step 5) |
|---|---|---|
| Number of GPUs | 0 | 1 |
| Slurm Account | `csci_ga_2271-2026fa` | same |
| Slurm Partition | `n2c48m24` (CPU) | `g2-standard-12` (L4) |
| Working Directory | `/scratch/<NetID>/cv_project` | same |
| Number of hours | 1 | 1 |

Launch → **Connect to VS Code** → menu ☰ → **Terminal → New Terminal**.
(Jupyter works too: in the file browser, **New → Terminal**.)

Why setup on CPU: installing packages barely uses the GPU, and GPU sessions are shut down after
**20 minutes of low GPU use**. The CUDA check at the end of setup will say `False` there; that's expected.

## 4. One-time setup (≈10–20 min, CPU session)
The Code Server terminal already runs inside a container (prompt `Singularity>`) and has no `singularity`
command, so we install Python straight into `/scratch`:
```bash
cd /scratch/$USER/cv_project/code
bash hpc/setup_env_direct.sh
```
On the CPU session it ends with `CUDA available: False` (no GPU there). That's fine.
Then **stop the session** (OOD → My Interactive Sessions → Delete).

(`hpc/setup_env.sh` is the Singularity-overlay alternative, for a terminal where `singularity` exists.)

## 5. Quick test (new Code Server session with 1 GPU, `g2-standard-12`)
```bash
source /scratch/$USER/cv_project/env.sh
cd /scratch/$USER/cv_project/code
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
If it prints `False` or errors: run `nvidia-smi`, note the CUDA version top right, and reinstall torch with a
matching wheel, e.g. `pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu124`.

Then generate one test image:
```bash
HF_HUB_OFFLINE=1 python generate.py --prompt "a dog on a sunny beach, long shadow" \
  --save-activations --act-pool 16 --out-dir /scratch/$USER/cv_project/test
```
Should print `device=cuda dtype=torch.float16` and save one image in a few seconds.

## 6. The real run (batch job)
Run `sbatch` from any Code Server terminal (a CPU session is enough to submit; the job gets its own GPU).
Close GPU sessions you're not using, since they count against your 300 GPU hours.
```bash
cd /scratch/$USER/cv_project/code
sbatch hpc/generate.sbatch --prompts-file prompts.txt --seeds 0 1 2
# with activations:
sbatch hpc/generate.sbatch --prompts-file prompts.txt --save-activations --act-pool 16 --act-steps 0 2 4 14
```
- Default: 1 × L4, 4 hours. For an A100 change `--partition` in `hpc/generate.sbatch` to `c12m85-a100-1`.
- If `sbatch: command not found` inside Code Server, run it directly in a GPU Code Server session instead:
  `source /scratch/$USER/cv_project/env.sh; HF_HUB_OFFLINE=1 python generate.py --prompts-file prompts.txt --out-dir /scratch/$USER/cv_project/outputs ...`
  The GPU stays busy, so it won't idle out, but it stops when the session's hours run out (rerun the same command to resume).
- The job has `--requeue`. If it gets preempted it restarts and **skips images already finished**
  (an image is finished once its line is in `metadata.jsonl`). Re-running the same command does the same.

## 7. Watch it
```bash
squeue -u $USER                                   # is it running?
tail -f /scratch/$USER/cv_project/logs/sd-gen-<jobid>.out
sacct -j <jobid> --format=JobID,State,Elapsed     # after it ends
scancel <jobid>                                   # stop it
```

## 8. Get results back
OOD **Files** → `/scratch/<NetID>/cv_project/outputs` → Download. For many files, zip first:
```bash
cd /scratch/$USER/cv_project && zip -rq outputs.zip outputs/images outputs/metadata.jsonl
```
Activations are big; keep them on `/scratch` and run the probes on HPC too.

## Budget and disk
| Setting (per image) | Disk |
|---|---|
| image only | ~0.4 MB |
| activations, pool 16, 4 steps | ~24 MB |
| activations, native size, all 15 steps | ~350 MB |

1000 images × native activations ≈ 350 GB, so pick `--act-pool` / `--act-steps` / `--act-layers` before a big run.
Do a run of ~20 prompts first, look at the images and timing in the log, then scale up.
