# FLUX: quick guide for the reconstruction work

This explains how FLUX images were generated, where they are saved, and
what the reconstruction script should use as input. 

## What was done

We used **FLUX.1-dev**, a pretrained text-to-image model. We did not train or
fine-tune it.

```text
200 COCO photos → one chosen caption per photo → FLUX → 200 generated PNGs
```

FLUX received the caption text, not the original photo. The model was loaded
once per job, then called separately for each caption.

| Setting | Value used |
| --- | --- |
| Model | `black-forest-labs/FLUX.1-dev` |
| Image size | 512 × 512 |
| Inference steps | 50 |
| Guidance scale | 3.5 |
| Seed for each image | Its COCO photo ID |
| Output format | RGB PNG |
| Hardware used successfully | 40 GB A100 on Rosa |
| Memory setup | bfloat16 weights, CPU offloading |

## The files to look at

| File | Purpose |
| --- | --- |
| `scripts/generate_flux_annotations.py` | Loads FLUX, reads captions, generates images, and saves manifests |
| `annotations_flux.sbatch` | Requests a GPU on Rosa and starts that Python script |
| `data/filtered_200/filtered_200.json` | Local input: 200 records containing `image_id` and `caption` |
| `filtered_200.json` | The same input after it was uploaded to the project root on Rosa |

The generation script has its own constants for size, steps, and guidance;
it does not read them from `base.yaml`.

## How the Python script calls FLUX

This is the essential part of the existing runner, shown for explanation:

```python
import torch
from diffusers import FluxPipeline

pipe = FluxPipeline.from_pretrained(
    "/scratch/hernap/FLUX.1-dev",
    torch_dtype=torch.bfloat16,
    use_safetensors=True,
    local_files_only=True,
)
pipe.enable_model_cpu_offload(device=torch.device("cuda"))

# Repeat this call for each photo's caption and image_id.
with torch.inference_mode():
    image = pipe(
        caption,
        height=512,
        width=512,
        num_inference_steps=50,
        guidance_scale=3.5,
        generator=torch.Generator().manual_seed(image_id),
    ).images[0]

image.convert("RGB").save(f"{image_id:012d}.png")
```

`caption` and `image_id` come from the input JSON. The filename pads the ID
with zeros to 12 digits. This code generates a new image from text; it does
not reconstruct an existing input image.

## Commands to run on Rosa

The commands below use Paola's account and paths. Use your own login and paths
if running under a different account. Model files must be accessible there.

**Connect from your Mac:**

```bash
ssh hernap@rosa.usi.ch
```

**Then, on Rosa:**

```bash
cd ~/Proj_GenAI
```

The working environment is `.venv` and the downloaded model is at
`/scratch/hernap/FLUX.1-dev`. If either needs setting up, follow steps 2–3 of
the longer guide. Its setup commands include the working CUDA PyTorch build
and model download instructions.

**Check the input without loading the model:**

```bash
.venv/bin/python scripts/generate_flux_annotations.py \
  --captions filtered_200.json --shard-size 50 --plan
```

Expected: 200 captions, four shards (groups of 50), and array indices `0-3`.

**Test one image:**

```bash
sbatch --nodes=1 --exclude='icsnode[08-16]' annotations_flux.sbatch \
  --captions filtered_200.json --shard-size 1 --shard-index 0 \
  --output outputs/flux-filtered-200-smoke \
  --offline --flux-path /scratch/hernap/FLUX.1-dev
```

**Submit all 200 images:**

```bash
sbatch --nodes=1 --exclude='icsnode[08-16]' --array=0-3%1 annotations_flux.sbatch \
  --captions filtered_200.json --shard-size 50 \
  --output outputs/flux-filtered-200 \
  --offline --flux-path /scratch/hernap/FLUX.1-dev
```

`--array=0-3%1` creates four tasks and runs one at a time. Each task loads the
model and generates its 50 images. `--offline` loads the downloaded model.
The Slurm script adds CPU offloading automatically. The node selection is
from the recorded A100 run; the 11 GB GPU test ran out of memory.

**Check jobs and count saved images:**

```bash
squeue -u hernap
find outputs/flux-filtered-200 -type f -name '*.png' | wc -l
```

The final count should be 200. Existing PNGs are skipped when rerunning with
the same settings and output path. Use a fresh output folder to generate again.

## Where the reconstruction script finds the images

The recorded run has this structure, both on Rosa and in the local copy:

```text
outputs/flux-filtered-200/shards-of-50/
├── shard-0000/
│   ├── manifest.json
│   └── images/flux/<12-digit-photo-ID>.png
├── shard-0001/ ...
├── shard-0002/ ...
└── shard-0003/ ...
```

Each manifest contains:

- `settings`: generation settings.
- `photos`: records with `image_id`, `caption`, and `seed`.

Use `image_id` to match a generated PNG with the real COCO photo. Read all four
shards. For this 200-photo input, filenames use **photo IDs**. The runner also
accepts full COCO caption JSON, but that mode uses **caption IDs** for filenames
and seeds, so do not assume both input formats behave identically.

**To copy the run to your Mac**, run from the local `Proj_GenAI` folder:

```bash
rsync -av --partial \
  hernap@rosa.usi.ch:/home/hernap/Proj_GenAI/outputs/flux-filtered-200/ \
  outputs/flux-filtered-200/
```

The previous guide records all 200 images as already copied locally. There is
no need to regenerate them just to begin reconstruction.

## What to build for reconstruction

Reconstruct each **real, FLUX, and SD3.5 image** with **both models**, using:

| Method | Steps |
| --- | --- |
| VAE only | Encode → decode |
| One step | Encode → add noise → predict clean latent once → decode |
| Full ODE inversion | Encode → integrate toward noise → integrate back → decode |

Use each reconstruction model's own pretrained VAE and latent/timestep
conventions. No training is needed. Apply the same preprocessing to all inputs
and compare each reconstruction with **its own prepared input image**.

**Decide next:**

- VAE: use the posterior mean or sample a latent.
- One step: noise level and seed.
- Inversion: time range, solver, and step count.
- Both model-based methods: prompt and guidance settings.
- Evaluation: error metric and how to measure runtime.

Test a few images first. Save each image's ID/type, reconstruction model,
method, settings, error, and runtime. Compare methods using AUROC and runtime
on a separate evaluation set.
