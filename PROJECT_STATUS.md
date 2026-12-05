# Project status — Where does Stable Diffusion plan the shadow?

**Question:** During denoising, when (which step) and where (which U-Net layer) does Stable Diffusion
represent an object's *shadow*, and does that happen at the same time as the object itself or later?
**Method:** Paper 1 style — generate images, pseudo-label shadow / object masks, train linear probes
on self-attention activations per (layer, step), compare emergence curves.

Legend: ✅ done · 🔄 in progress · ⏳ pending · ❓ decision needed · ⭐ stretch goal
Time = rough hands-on working time (not waiting for queues). Total remaining ≈ 50–65 h (+6–10 h stretch).

_Last updated: 2026-12-04_

---

| # | Task | What it is | Status | Est. time |
|---|---|---|---|---|
| **0** | **Setup** | | ✅ | — |
| 0.1 | Image generator | Prompt → image with SD v1.4 (LMS, 15 steps), hand-written denoising loop | ✅ | — |
| 0.2 | Activation capture | Save 16 self-attention layers at every step; hooks verified not to change output | ✅ | — |
| 0.3 | Resume support | Restarted jobs skip finished images | ✅ | — |
| 0.4 | HPC environment | Python + packages + model in `/scratch` (Miniforge) | ✅ | — |
| 0.5 | HPC GPU access | A100 works; GPU only in Jupyter sessions and batch jobs | ✅ | — |
| 0.6 | Batch-job test | 12 images + activations, ~1.1 s/image | ✅ | — |
| **1** | **Dataset** | | 🔄 | ≈ 12–17 h |
| 1.1 | Prompt generator | 1000 templated prompts (object × scene × lighting), never says "shadow"; unique seed per image | ✅ | — |
| 1.1b | Pilot run | Generate 40 images, check how many have clear shadows | ✅ | — |
| 1.1c | Prompts v2 | Hard surfaces, direct sun, "full view, wide shot", fewer problem objects, negative prompt → `prompts_v2_1000.txt`, `prompts_v2_pilot.txt` | ✅ | — |
| 1.1d | A/B pilot on HPC | 3 variants × 40 prompts (`pilot_v2_ab_review.csv`): plain 17 clear, +framing 14, +negative 16 vs v1 16 → wording barely matters; ~40% clear is SD v1.4's limit | ✅ | — |
| 1.1e | Pass 1: oversample | `prompts_v2_all.txt` (all 1320 combos) × 2 seeds = 2640 images, no activations. Code ready + tested (`--seeds-per-prompt`) | ⏳ **you: sbatch** | ~1 h (mostly GPU) |
| 1.1f | Pass 2: activations for kept | Job 57439: 1000/1000 images, 16 layers × 15 steps @ pool 16, 24 min, **84 GB**. `compare_images.py`: **1000/1000 pixel-identical to pass 1** → pass-1 labels match pass-2 activations | ✅ | — |
| 1.2 | Storage decision | `/scratch` is one shared 65 TB disk, 94% full (4.1 TB free), no per-user quota shown. **Decision:** all 16 layers × all 15 steps, pool 16 (~95 MB/image), capped at the **1000** highest-scoring kept images (`shadow_score.py --max-keep 1000`) → ~95 GB | ✅ | — |
| 1.3 | Full generation | 1000 images + activations on HPC | ⏳ | ~1 h |
| 1.4 | Shadow detector | **SILT** (`shadow_detect.py`, `weights/silt_pvt_b5_sbu.pth`). Masks find real cast shadows; raw shadow % alone doesn't predict hand ratings (AUC 0.58) because it also marks dark objects, tile gaps, building shade | ✅ | — |
| 1.4b | Cast-shadow filter | `shadow_score.py`: SILT shadow outside the object, no thin lines, within 0.5·√(object area) px of the object, ÷ object area. AUC 0.74; median clear 0.34 / weak 0.12 / none 0.02. Filter (score ≥ 0.10, object 1–45%) keeps 91/160, clear 39% → 62%, keeps 56/63 clear, no-shadow 25% → 9%. Writes `keep.txt` | ✅ | — |
| 1.4c | Label pass 1 on HPC | Job 57386 (~40 min on A100): masks in `pass1/labels/`, **1714/2640 (65%) pass the filter**, capped to the top 1000 by cast score → `pass1/keep.txt` | ✅ | — |
| 1.5 | Shadow labels | Run the detector on all images → shadow masks | ⏳ | 1–2 h |
| 1.6 | Object labels | **TRACER TE-7** (`object_detect.py`, `weights/tracer_te7.pth`, 267 MB from GitHub release, safe load, no ImageNet download). Clean masks on the pilot. Patched one hard-coded `.cuda()` in `third_party/TRACER/modules/att_modules.py` | ✅ code; runs in 1.4c | — |
| 1.7 | Dark-pixel control mask | `dark_labels.py`: per image the darkest pixels with the same area as its shadow mask (`dark`) + dark pixels that are not shadow (`dark_nonshadow`). Pilot: dark-vs-shadow IoU median 0.48 → related but distinct, a useful control. Code ✅; run on pass 1 (CPU, minutes) | 🔄 run on HPC | 10 min |
| 1.8 | QC + split | Drop images with tiny/no shadow, hand-check ~50, train/test split | ⏳ | 2 h |
| **2** | **Probing** | | ⏳ | ≈ 8–12 h |
| 2.1 | Probe code | `probe.py`: per (layer, step) 1×1 linear probe, logits upsampled to 128², BCE with pos_weight; split by prompt 75/25; metrics Dice / IoU / pixel AP (+ chance AP); all labels in one pass; also probes the noisy latent (cheap pixel baseline, 3.2) and reports a position-prior baseline (average training mask). Resumes by layer. `plot_probes.py`: layer×step heatmaps + emergence curves + "step reaching 50% / 90%" table. `hpc/probe.sbatch` runs the full sweep. **Tested end to end on 24 Mac images** (1,275 probes in 1 min): object decodable ~1 step before shadow; shadow decodable from U-Net ~6 steps before the noisy latent shows it — pipeline check only (6 test images) | ✅ | — |
| 2.2 | Pilot probe | 1 layer × 1 step × shadow, to debug the pipeline | ⏳ | 1–2 h |
| 2.3 | Full sweep | Job 57532 (25 min): 16 layers + latent × 15 steps × {shadow, cast, object, dark, dark_ns} on 1000 images (756 train / 244 test) → `results/probes.csv`, figures in `results/figs/` | ✅ | — |
| 2.4 | Metrics | AP (main), Dice, IoU, chance + position-prior baselines | ✅ | — |
| **3** | **Controls & baselines** | | ⏳ | ≈ 5 h |
| 3.1 | Random-model control | Same probes on an untrained U-Net fed the exact same inputs (job 58701) → `results/probes_random.csv`, dash-dot curves in `results/figs/emergence_ap.png`, `heatmap_ap_random.png`. Object: random ≤ prior at all steps → object layout is learned. Shadow: random gets 0.42 → 0.64 (tracks the noisy latent: darkness in the input), trained 0.59 → 0.82; the learned part dominates early (69% of the gain over prior at step 0, 36% at the end). Cast shadow: 70–95% of gain beyond random → learned. Dark pixels: random nearly matches trained late (0.72 vs 0.80) | ✅ | — |
| 3.2 | Pixel baseline | Shadow detector on the noisy intermediate images: does the model know before pixels show it? | ⏳ | 2 h |
| 3.3 | Dark vs shadow | Compare shadow probe to dark-pixel probe | ⏳ | 1 h |
| 3.4 | Error bars | `probe.py --per-image` saves each test image's AP/Dice (+ probe feature mean/std for 4.3); `bootstrap.py` resamples test prompts → 95% CIs on curves and on emergence-step gaps (cast vs object). Both tested on 24 Mac images. Needs the second sweep (`results/probes_v2.csv`, ~25 min GPU) | 🔄 | 30 min |
| **4** | **Analysis** | | ⏳ | ≈ 6 h |
| 4.1 | Heatmaps | Probe score for layer × step, per property | ⏳ | 2 h |
| 4.2 | Emergence curves | Shadow vs object score over steps — the main result | ⏳ | 2 h |
| 4.3 | Qualitative figure | Probe predictions across steps (like Paper 1 Fig. 1) | ⏳ | 2 h |
| **5** | **Stretch** | | ⭐ | 6–10 h |
| 5.1 | Intervention | Move the object in the activations; does the shadow follow? | ⭐ | 6–10 h |
| **6** | **Write-up** | | ⏳ | ≈ 16–23 h |
| 6.1 | Related work | Zhan et al. (arXiv 2310.06836, NeurIPS 2024) **confirmed**: probes SD features for object–shadow association on real images, finds SD strong on shadows and that timesteps differ. Our angle: per-pixel shadow emergence *during generation*, vs object timing. Read it fully + cite | 🔄 | 2 h |
| 6.2 | Paper | 4–9 page LaTeX report | ⏳ | 10–15 h |
| 6.3 | Presentation | Slides + demo notebook / code walkthrough | ⏳ | 4–6 h |

---

## Open decisions
- **Deadline:** original plan said Nov 30 — confirm the current one.
- **Dataset size:** Paper 1 used 1000 generated → 617 after filtering.

## Log
- 2026-12-04 — HPC pipeline verified end to end (batch job, A100, 12 images).
- 2026-12-04 — 1.1 done: 1000 templated prompts, per-image seeds. Pilot job 56901 submitted.
- 2026-12-04 — Pilot reviewed: 16 clear / 13 weak / 11 none; 8 missing objects. Best: "strong sunlight, clear sky", hard ground (plaza, pavement, desert). Worst: grass, parking lot, beach, golden-hour/backlit (sun in frame). Some animals have blue-face artifacts.
- 2026-12-04 — Prompts v2 written (1320 combos → 1000 prompts; v1 still reproducible via `--version v1`).
- 2026-12-04 — Mac check, 4 prompts: v2 + framing + negative and plain v2 both weak (objects missing: round table, picnic table; flat light). Too few to judge → A/B on HPC. Framing and negative prompt now optional.
- 2026-12-04 — HPC A/B pilot reviewed (120 images): no variant beats ~40% clear. Recommend plain v2 + oversample/filter; shadow detector (1.4) becomes the filter, so it moves up.
- 2026-12-04 — Oversample approved. Added `--seeds-per-prompt`, `--only-stems`, `compare_images.py`, deterministic CUDA; tested on Mac. Shortlisted SILT / SSISv2. Zhan et al. confirmed as close prior work.
- 2026-12-04 — 1.4 started: SILT cloned + read; `shadow_detect.py` wrapper (SILT's crop TTA, safe checkpoint loading) works end to end with untrained weights (~2.4 s/image on Mac).
- 2026-12-04 — SILT trained checkpoint run on 160 pilot images. Shadow fraction vs hand rating: clear median 0.15, weak 0.12, none 0.12, AUC 0.58 → raw fraction is not a usable filter. Overlays show good cast-shadow recall plus false positives on dark objects, tile gaps, building shade. Plan: object masks (TRACER) → cast-shadow-touching-object score.
- 2026-12-04 — TRACER TE-7 added (`object_detect.py`); `shadow_score.py` cast-shadow filter: AUC 0.74, clear rate 39% → 62% on pilot. `hpc/label.sbatch` labels a whole run and writes `keep.txt` for pass 2. Pass 1 job submitted by user (~50 min).
- 2026-12-04 — Pass 1 done; labelling job 57367 submitted. Storage decided (1.2): 15 steps × 16 layers @ pool 16, max 1000 images (~95 GB); added `--max-keep`.
- 2026-12-04 — HPC labelling fixes: `third_party/` re-cloned on HPC (upload dropped it); torchvision pinned to 0.29.1 to match torch 2.14.1+cu126 (timm install had pulled 0.29.2). Two cloud-node start failures, then job 57386 ran: 1714/2640 kept. Detectors now resume (reuse finished masks); `label_run.sh` labels a run locally.
- 2026-12-04 — Pass 2 first attempt read an uncapped keep list (1714) → cancel + recap + resubmit. In parallel: `dark_labels.py`, `probe.py`, `plot_probes.py`, `hpc/probe.sbatch` written and tested end to end on 24 local images with activations.
- 2026-12-05 — Pass 2 done (job 57439, 24 min, 84 GB); all 1000 images pixel-identical to pass 1. Dataset ready for probing.
- 2026-12-05 — **First results** (best-layer AP, test set; "progress" = from position prior to own best):
  1. Shadow layout is decodable from step 0 (AP 0.59 vs prior 0.34) and ~90% done by step 4 of 15. The noisy latent alone lags far behind (0.35 at step 0, only 0.66 at the end vs 0.82) → the U-Net "knows" shadows well before pixels show them.
  2. All shadows emerge at the same time as the object (52% vs 51% at step 0, 90% vs 91% at step 4).
  3. The object's own cast shadow lags ~2 steps (36% at step 0; 90% at step 6 vs object step 4) — candidate headline, needs CIs + difficulty check.
  4. Darkness: area-matched dark pixels track shadow almost exactly, but dark-not-shadow is weakly decodable (chance-corrected 0.26 vs shadow 0.76) → decodable darkness is mostly shadow.
  5. Layers fairly uniform after 16×16 pooling; mid (8×8) weakest; shadow best dec3_l2, object/cast best dec2_l1. Don't over-read layer differences.
  Open checks: random-weights U-Net control (is step-0 knowledge trivial?), bootstrap CIs on timing, size/difficulty check for cast vs object.
- 2026-12-05 — While the random control runs: `probe.py` now writes per-image metrics (`--per-image`) and saves feature mean/std with the probe weights; new `bootstrap.py` (prompt-level bootstrap, layer re-picked per resample) for CIs on emergence timing. Second sweep to submit as a parallel GPU job.
- 2026-12-05 — **Random-weights control done.** Step-0 shadow knowledge is learned (trained 0.59 vs random 0.42 vs prior 0.34); object knowledge is entirely learned (random below prior — a 1×1 probe on random features can't even express the position prior). Late-step shadow decoding is partly just darkness already visible in the input (random 0.64, latent 0.66 vs trained 0.82), so the paper should emphasise early steps and the cast shadow, which stays mostly learned (trained 0.63 vs random 0.31). Second sweep (job 58754, per-image metrics) running.
