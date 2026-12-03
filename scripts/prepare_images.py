"""Center-crop matched triplets and export the reconstruction inputs as PNGs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps


def main():
    data = Path(__file__).resolve().parents[1] / "data"
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    size = manifest["flux_generation"]["size"]
    output = data / "prepared"
    output.mkdir(exist_ok=True)

    with TemporaryDirectory(dir=output) as staging:
        staging = Path(staging)
        for sample in manifest["samples"]:
            for source, original in sample["images"].items():
                relative_path = Path(source) / f"{sample['image_id']:012d}.png"
                destination = output / relative_path
                destination.parent.mkdir(exist_ok=True)
                temporary_image = staging / "image.png"

                with Image.open(data / original) as image:
                    oriented = ImageOps.exif_transpose(image).convert("RGB")
                    prepared = ImageOps.fit(
                        oriented, (size, size), method=Image.Resampling.LANCZOS
                    )
                    prepared.save(temporary_image)

                temporary_image.replace(destination)
                sample["images"][source] = relative_path.as_posix()

        manifest["preprocessing"] = {
            "crop": "center",
            "size": [size, size],
            "resampling": "lanczos",
            "color_mode": "RGB",
            "format": "PNG",
        }
        temporary_manifest = staging / "manifest.json"
        temporary_manifest.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        temporary_manifest.replace(output / "manifest.json")

    print(f"Prepared {len(manifest['samples'])} triplets in {output}")


if __name__ == "__main__":
    main()
