"""Prepare a seeded sample of matched RAISE, DALL·E 3, and Midjourney images."""

import argparse
import csv
import io
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from zipfile import ZipFile

from PIL import Image, ImageOps


ARCHIVE_URL = "https://zenodo.org/records/10066460/files/synthbuster.zip?download=1"
ARCHIVE_ROOT = "synthbuster"
SOURCES = ("real", "dalle3", "midjourney-v5")
SIZE = (512, 512)


class RemoteZip(io.RawIOBase):
    """Give ZipFile seekable access to the public archive using HTTP ranges."""

    def __init__(self):
        super().__init__()
        self.position = 0
        _, self.size = self.fetch(0, 0)

    def fetch(self, start, end):
        request = Request(ARCHIVE_URL, headers={"Range": f"bytes={start}-{end}"})
        with urlopen(request, timeout=90) as response:
            prefix = f"bytes {start}-{end}/"
            content_range = response.headers.get("Content-Range", "")
            if response.status != 206 or not content_range.startswith(prefix):
                raise OSError("Zenodo did not honor the byte range. Use --archive with a local ZIP.")
            data = response.read()
        if len(data) != end - start + 1:
            raise OSError("Zenodo returned an incomplete byte range.")
        return data, int(content_range.removeprefix(prefix))

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        position = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence] + offset
        if position < 0:
            raise OSError("Cannot seek before the start of the archive.")
        self.position = position
        return position

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.position + size, self.size)
        if end <= self.position:
            return b""
        data, _ = self.fetch(self.position, end - 1)
        self.position = end
        return data


def raise_urls(index):
    with index.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if "TIFF" not in (reader.fieldnames or []):
            raise ValueError("The RAISE-1k CSV needs its official TIFF column.")
        urls = {}
        for row in reader:
            url = row["TIFF"].strip()
            parsed = urlsplit(url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ValueError(f"Invalid TIFF URL in RAISE-1k CSV: {url!r}")
            urls[Path(parsed.path).stem.lower()] = url
    return urls


def matched_prompts(archive, urls):
    with archive.open(f"{ARCHIVE_ROOT}/prompts.csv") as raw:
        rows = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", newline=""))
        prompts = {
            row["image name (matching Raise-1k)"].strip().lower(): row["Prompt"].strip()
            for row in rows
        }
    names = set(archive.namelist())
    return {
        scene: prompt for scene, prompt in prompts.items()
        if scene in urls and prompt
        and all(f"{ARCHIVE_ROOT}/{source}/{scene}.png" in names for source in SOURCES[1:])
    }


def prepare_image(raw, destination):
    destination.parent.mkdir(exist_ok=True)
    with Image.open(raw) as image:
        oriented = ImageOps.exif_transpose(image).convert("RGB")
        ImageOps.fit(oriented, SIZE, method=Image.Resampling.LANCZOS).save(destination)


def prepare(args, archive):
    urls = raise_urls(args.raise_index)
    prompts = matched_prompts(archive, urls)
    if len(prompts) < args.count:
        raise ValueError(f"Found only {len(prompts)} matched scenes for {args.count} requested.")
    selected = random.Random(args.seed).sample(sorted(prompts), args.count)
    print(f"Selected {len(selected)} of {len(prompts)} matched scenes with seed {args.seed}.", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    samples = []
    with TemporaryDirectory(dir=args.output) as directory:
        staging = Path(directory)
        for scene in selected:
            images = {source: f"{source}/{scene}.png" for source in SOURCES}
            with urlopen(urls[scene], timeout=120) as response:
                prepare_image(io.BytesIO(response.read()), staging / images["real"])
            for source in SOURCES[1:]:
                with archive.open(f"{ARCHIVE_ROOT}/{images[source]}") as raw:
                    prepare_image(raw, staging / images[source])
            samples.append({
                "image_id": int(scene[1:-1], 16),
                "raise_id": scene,
                "caption": prompts[scene],
                "images": images,
            })
            print(f"Prepared {len(samples)}/{len(selected)} triplets", flush=True)
        for sample in samples:
            for name in sample["images"].values():
                destination = args.output / name
                destination.parent.mkdir(exist_ok=True)
                (staging / name).replace(destination)
        manifest = {
            "dataset": "RAISE-1k and Synthbuster",
            "sources": list(SOURCES),
            "sample_seed": args.seed,
            "preprocessing": {"crop": "center", "size": list(SIZE), "resampling": "lanczos",
                              "color_mode": "RGB", "format": "png"},
            "samples": samples,
        }
        path = staging / "manifest.json"
        path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        path.replace(args.output / "manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raise-index", type=Path, required=True, help="Official RAISE-1k CSV")
    parser.add_argument("--archive", type=Path, help="Local Synthbuster ZIP instead of Zenodo byte ranges")
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("data/synthbuster/prepared"))
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive.")
    if args.archive:
        with ZipFile(args.archive) as archive:
            prepare(args, archive)
    else:
        with RemoteZip() as remote, ZipFile(remote) as archive:
            prepare(args, archive)


if __name__ == "__main__":
    main()
