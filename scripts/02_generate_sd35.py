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

import argparse
from fcntl import LOCK_EX, LOCK_NB, flock
import json
import random
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    from diffusers import StableDiffusion3Pipeline

# ── Config ────────────────────────────────────────────────────────────────────

ROOT = Path(__file__).parent.parent          # project root (Proj_GenAI/)

with open(ROOT / "base.yaml") as f:
    cfg = yaml.safe_load(f)

FILTERED_ANN_DIR = ROOT / "data" / "filtered" / "coco" / "annotations"
OUT_DIR          = ROOT / "data" / "generated" / "sd35"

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
    from pycocotools.coco import COCO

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

def load_pipeline(model_id: str, offline: bool = False) -> "StableDiffusion3Pipeline":
    import torch
    from diffusers import StableDiffusion3Pipeline

    print(f"Loading {model_id} …")
    # A100 has 40GB VRAM — load everything to GPU directly.
    # Do NOT call enable_model_cpu_offload() after .to("cuda"); they conflict.
    pipe = StableDiffusion3Pipeline.from_pretrained(
        model_id,
        revision=(
            "b940f670f0eda2d07fbb75229e779da1ad11eb80"
            if model_id == MODEL_ID and not offline
            else None
        ),
        torch_dtype=torch.bfloat16,
        local_files_only=offline,
    ).to("cuda")
    print(f"Model loaded. VRAM used: {torch.cuda.memory_allocated()/1e9:.1f} GB")
    return pipe


# ── Generation ────────────────────────────────────────────────────────────────

def generate(pipe: "StableDiffusion3Pipeline", records: list[dict], output: Path = OUT_DIR) -> None:
    import torch
    from tqdm import tqdm

    for rec in tqdm(records, desc="Generating SD3.5"):
        dst = output / f"{rec['image_id']:012d}.png"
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

        temporary = dst.with_suffix(".tmp")
        image.save(temporary, format="PNG")
        temporary.replace(dst)

    n_done = len(list(output.glob("*.png")))
    print(f"\nDone. {n_done} images in {output}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captions", type=Path, help="JSON list of image_id and caption records")
    parser.add_argument("--output", type=Path, default=OUT_DIR)
    parser.add_argument("--sd35-path", type=Path, help="Load a local Diffusers checkpoint offline")
    parser.add_argument("--plan", action="store_true", help="Print the image count without loading the model")
    args = parser.parse_args()
    output = args.output.resolve()

    if args.captions:
        from Flux.generate_flux import caption_inputs

        try:
            records = caption_inputs(args.captions)
        except (OSError, KeyError, TypeError, ValueError) as error:
            parser.error(f"Invalid captions file: {error}")
        if any("caption_id" in record for record in records):
            parser.error("--captions requires one caption record per image ID.")
        manifest = output / "captions.json"
    else:
        manifest = output.parent / "sd35_captions.json"
        records = json.loads(manifest.read_text()) if manifest.exists() else load_records(
            FILTERED_ANN_DIR, N_IMAGES, SEED
        )

    print(f"Selected {len(records)} images.")
    if args.plan:
        return
    if args.captions and output == OUT_DIR:
        parser.error("Use a separate --output directory when supplying --captions.")
    model_id = MODEL_ID
    if args.sd35_path:
        weights = args.sd35_path.expanduser().resolve()
        if not (weights / "model_index.json").is_file():
            parser.error(f"No Diffusers model_index.json in {weights}.")
        model_id = str(weights)

    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        if manifest.exists():
            if records != json.loads(manifest.read_text()):
                parser.error("Output already contains a different caption manifest.")
        else:
            if args.captions and any(output.glob("*.png")):
                parser.error("Output already contains images without a matching caption manifest.")
            temporary = manifest.with_suffix(".tmp")
            temporary.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            temporary.replace(manifest)
        if all((output / f"{rec['image_id']:012d}.png").is_file() for rec in records):
            print(f"Already complete: {output}")
            return
        pipe = load_pipeline(model_id, offline=args.sd35_path is not None)
        generate(pipe, records, output)


if __name__ == "__main__":
    main()
