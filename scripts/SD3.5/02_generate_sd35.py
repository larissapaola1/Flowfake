"""
Step 2 — generate one image per filtered COCO caption with SD3.5 Medium.

Reads:   data/filtered/coco/annotations/captions_val2017.json
         base.yaml  (image size, model id, generation settings)

Writes:  data/generated/sd35/<image_id>.png   (one per caption)
         data/generated/sd35_captions.json    (image_id → caption used)

Resume-safe: skips images that already exist.
Run on the cluster (gpu partition, A100 node):
    sbatch scripts/sd35_generate.sh
"""

import json
import random
from pathlib import Path

import torch
import yaml
from diffusers import StableDiffusion3Pipeline
from pycocotools.coco import COCO
from tqdm import tqdm

# ── Config ────────────────────────────────────────────────────────────────────

ROOT = Path(__file__).parent.parent          # project root (Proj_GenAI/)

with open(ROOT / "base.yaml") as f:
    cfg = yaml.safe_load(f)

FILTERED_ANN_DIR = ROOT / "data" / "filtered" / "coco" / "annotations"
OUT_DIR          = ROOT / "data" / "generated" / "sd35"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID   = cfg["models"]["sd35"]["id"]       # stabilityai/stable-diffusion-3.5-medium
GEN_STEPS  = cfg["models"]["sd35"]["steps"]    # 40
GEN_CFG    = cfg["models"]["sd35"]["cfg"]      # 4.5
IMAGE_SIZE = cfg["image"]["size"]              # 512
SEED       = cfg["seed"]                       # 0

N_IMAGES   = 200    # number of images to generate


# ── Load captions ─────────────────────────────────────────────────────────────

def load_records(ann_dir: Path, n: int, seed: int) -> list[dict]:
    """
    Return a fixed random sample of N records, each with:
      image_id  — COCO image id (int)
      caption   — one caption for that image (str)
    """
    coco_caps = COCO(str(ann_dir / "captions_val2017.json"))

    image_ids = sorted(coco_caps.imgs.keys())
    records = []
    for img_id in image_ids:
        ann_ids = coco_caps.getAnnIds(imgIds=img_id)
        anns    = coco_caps.loadAnns(ann_ids)
        if anns:
            records.append({
                "image_id": img_id,
                "caption":  anns[0]["caption"].strip(),
            })

    random.seed(seed)
    return random.sample(records, min(n, len(records)))


# ── Pipeline ──────────────────────────────────────────────────────────────────

def load_pipeline(model_id: str) -> StableDiffusion3Pipeline:
    print(f"Loading {model_id} …")
    # A100 has 40GB VRAM — load everything to GPU directly.
    # Do NOT call enable_model_cpu_offload() after .to("cuda"); they conflict.
    pipe = StableDiffusion3Pipeline.from_pretrained(
             "stabilityai/stable-diffusion-3.5-medium",
             revision="b940f670f0eda2d07fbb75229e779da1ad11eb80",
             torch_dtype=torch.bfloat16,
    ).to("cuda")
    print(f"Model loaded. VRAM used: {torch.cuda.memory_allocated()/1e9:.1f} GB")
    return pipe


# ── Generation ────────────────────────────────────────────────────────────────

def generate(pipe: StableDiffusion3Pipeline, records: list[dict]) -> None:
    for rec in tqdm(records, desc="Generating SD3.5"):
        dst = OUT_DIR / f"{rec['image_id']:012d}.png"
        if dst.exists():
            continue   # resume-safe: skip already-generated images

        image = pipe(
            prompt=rec["caption"],
            height=IMAGE_SIZE,
            width=IMAGE_SIZE,
            num_inference_steps=GEN_STEPS,
            guidance_scale=GEN_CFG,
            generator=torch.Generator("cuda").manual_seed(rec["image_id"]),
        ).images[0]

        image.save(dst, format="PNG")

    n_done = len(list(OUT_DIR.glob("*.png")))
    print(f"\nDone. {n_done} images in {OUT_DIR}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print("Loading captions …")
    records = load_records(FILTERED_ANN_DIR, N_IMAGES, SEED)
    print(f"Selected {len(records)} images.")

    # Save caption manifest (skip if already exists from a previous run)
    manifest = OUT_DIR.parent / "sd35_captions.json"
    if not manifest.exists():
        with open(manifest, "w") as f:
            json.dump(records, f, indent=2, ensure_ascii=False)
        print(f"Caption manifest saved to {manifest}")
    else:
        print(f"Caption manifest already exists at {manifest} — loading it.")
        with open(manifest) as f:
            records = json.load(f)

    pipe = load_pipeline(MODEL_ID)
    generate(pipe, records)


if __name__ == "__main__":
    main()
