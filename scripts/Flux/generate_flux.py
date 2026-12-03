"""Generate one FLUX.1-dev image per supplied caption."""

import argparse
import json
from fcntl import LOCK_EX, LOCK_NB, flock
from math import ceil
from pathlib import Path


CAPTIONS_FILE = Path("data/filtered/coco/annotations/captions_val2017.json")
FLUX_MODEL = "black-forest-labs/FLUX.1-dev"
IMAGE_SIZE = 512
STEPS = 50
GUIDANCE = 3.5


def caption_inputs(path):
    dataset = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(dataset, list):
        return photo_caption_inputs(dataset)
    file_names = {image["id"]: image["file_name"] for image in dataset["images"]}
    captions = []
    seen = set()
    for annotation in sorted(dataset["annotations"], key=lambda ann: (ann["image_id"], ann["id"])):
        caption_id = annotation["id"]
        image_id = annotation["image_id"]
        caption = annotation["caption"]
        if type(caption_id) is not int or caption_id < 0 or caption_id in seen:
            raise ValueError(f"Invalid or duplicate caption ID {caption_id!r}")
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError(f"Missing text for caption {caption_id}")
        seen.add(caption_id)
        captions.append({
            "image_id": image_id,
            "file_name": file_names[image_id],
            "caption_id": caption_id,
            "caption": caption,
            "seed": caption_id,
        })
    if not captions:
        raise ValueError("The dataset has no caption annotations")
    return captions


def photo_caption_inputs(rows):
    if not rows:
        raise ValueError("The dataset has no photo captions")
    captions = []
    seen = set()
    for row in rows:
        image_id = row["image_id"]
        caption = row["caption"]
        if type(image_id) is not int or image_id < 0 or image_id in seen:
            raise ValueError(f"Invalid or duplicate image ID {image_id!r}")
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError(f"Missing text for image {image_id}")
        seen.add(image_id)
        captions.append({"image_id": image_id, "caption": caption, "seed": image_id})
    return captions


def run_generation(parser, args, output, model_id, captions):
    settings = {
        "size": IMAGE_SIZE,
        "models": {"flux": {"id": model_id, "steps": STEPS, "cfg": GUIDANCE}},
    }
    if args.cpu_offload:
        settings["cpu_offload"] = True
    record = {"settings": settings, "photos": captions}
    images = output / "images" / "flux"
    images.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.json"

    with (output / ".lock").open("a") as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f"Another process is using {output}\n")
        has_manifest = manifest.is_file()
        if has_manifest and json.loads(manifest.read_text(encoding="utf-8")) != record:
            parser.error("The output folder contains a different run. Choose a new --output directory.")
        pending = []
        for caption in captions:
            output_id = caption.get("caption_id", caption["image_id"])
            path = images / f"{output_id:012d}.png"
            if not path.exists():
                pending.append((caption, path))
        if not has_manifest and len(pending) != len(captions):
            parser.error("The output folder contains images without a matching manifest. Choose a new --output directory.")
        if pending:
            import torch
            from diffusers import FluxPipeline

            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                parser.exit(1, "This batch runner needs a CUDA GPU with bfloat16 support.\n")
            if not has_manifest:
                temp = manifest.with_suffix(".tmp")
                temp.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                temp.replace(manifest)

            print(f"Loading {model_id} for {len(pending)} images", flush=True)
            with torch.inference_mode():
                pipe = FluxPipeline.from_pretrained(
                    model_id, torch_dtype=torch.bfloat16, use_safetensors=True,
                    local_files_only=args.offline,
                )
                if args.cpu_offload:
                    pipe.enable_model_cpu_offload(device=torch.device("cuda"))
                else:
                    pipe.to("cuda")
                for caption, path in pending:
                    caption_id = caption.get("caption_id")
                    source = f"caption {caption_id}" if caption_id is not None else f"photo {caption['image_id']}"
                    print(f"Generating FLUX image for {source}", flush=True)
                    image = pipe(
                        caption["caption"], height=IMAGE_SIZE, width=IMAGE_SIZE,
                        num_inference_steps=STEPS, guidance_scale=GUIDANCE,
                        generator=torch.Generator().manual_seed(caption["seed"]),
                    ).images[0]
                    temp = path.with_suffix(".tmp")
                    image.convert("RGB").save(temp, format="PNG")
                    temp.replace(path)
    print(f"{len(captions)} images in {images}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captions", type=Path, default=CAPTIONS_FILE,
                        help="COCO captions JSON or a list of image_id and caption records")
    parser.add_argument("--output", type=Path, default=Path("outputs/annotations-flux"))
    parser.add_argument("--shard-size", type=int, default=50, help="Captions per shard (default: 50)")
    parser.add_argument("--shard-index", type=int, help="Generate just this zero-based shard")
    parser.add_argument("--plan", action="store_true", help="Print counts and array bounds without loading FLUX")
    parser.add_argument("--flux-path", type=Path, help="Use a complete local FLUX Diffusers folder")
    parser.add_argument("--offline", action="store_true", help="Use only downloaded model files")
    parser.add_argument("--cpu-offload", action="store_true", help="Keep idle model components in system RAM")
    args = parser.parse_args()
    if args.shard_size < 1:
        parser.error("--shard-size must be positive")

    try:
        captions = caption_inputs(args.captions)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(f"Invalid COCO captions file {args.captions}: {error}")
    shard_count = ceil(len(captions) / args.shard_size)
    if args.plan:
        print(f"{len(captions)} captions, {shard_count} shards of up to {args.shard_size} images")
        print(f"Slurm array range: 0-{shard_count - 1}")
        return

    output = args.output
    if args.shard_index is not None:
        if not 0 <= args.shard_index < shard_count:
            parser.error(f"--shard-index must be between 0 and {shard_count - 1}")
        start = args.shard_index * args.shard_size
        captions = captions[start:start + args.shard_size]
        output = output / f"shards-of-{args.shard_size}" / f"shard-{args.shard_index:04d}"

    model_id = FLUX_MODEL
    if args.flux_path is not None:
        model_path = args.flux_path.expanduser().resolve()
        if not (model_path / "model_index.json").is_file():
            parser.error("--flux-path must point to a complete Diffusers folder containing model_index.json")
        model_id = str(model_path)

    run_generation(parser, args, output, model_id, captions)


if __name__ == "__main__":
    main()
