"""save coco photos and annotations after dropping photos tagged person"""

import json
from fcntl import LOCK_EX, flock
from pathlib import Path
from random import Random
from shutil import copyfile
from tempfile import TemporaryDirectory

from pycocotools.coco import COCO

raw = Path("data/raw/coco")
filtered = Path("data/filtered/coco")
instances_file = "instances_val2017.json"  # object labels and locations
captions_file = "captions_val2017.json"  # photo descriptions for prompts
instances = COCO(str(raw / "annotations" / instances_file))
captions = COCO(str(raw / "annotations" / captions_file))

person_ids = instances.getCatIds(catNms=["person"])
if not person_ids:  # stop if the person category is missing
    raise ValueError("the coco instances file is missing the person category")
people = set(instances.getImgIds(catIds=person_ids))  # gather image ids tagged person
image_ids = (instances.imgs.keys() & captions.imgToAnns.keys()) - people  # keep captioned photos without person labels
images = instances.loadImgs(sorted(image_ids))  # sort ids so the seeded sample is repeatable

filtered.parent.mkdir(parents=True, exist_ok=True)
with TemporaryDirectory(dir=filtered.parent, prefix=".coco-") as temp_dir:
    export = Path(temp_dir) / "coco"  # stage the full export before replacing the old one
    (export / "val2017").mkdir(parents=True)
    (export / "annotations").mkdir()

    for image in images:
        filename = image["file_name"]
        copyfile(raw / "val2017" / filename, export / "val2017" / filename)  # copy each jpg as-is

    for filename, dataset in ((instances_file, instances.dataset), (captions_file, captions.dataset)):
        subset = {
            **dataset,  # keep metadata like licenses and categories
            "images": [image for image in dataset["images"] if image["id"] in image_ids],
            "annotations": [ann for ann in dataset["annotations"] if ann["image_id"] in image_ids],  # keep every annotation for those photos
        }
        (export / "annotations" / filename).write_text(
            json.dumps(subset, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    with (filtered.parent / ".coco.lock").open("a") as lock:
        flock(lock, LOCK_EX)  # only one run swaps the export at a time
        previous = Path(temp_dir) / "previous"
        try:
            if filtered.exists():
                filtered.rename(previous)
            export.rename(filtered)
        except BaseException:
            if previous.exists() and not filtered.exists():
                previous.rename(filtered)  # restore the old export if the swap failed
            raise

print(f"saved {len(images)} photos and matching annotations to {filtered}")
for image in Random(0).sample(images, min(10, len(images))):  # preview the same pilot photos each run
    caption = min(captions.imgToAnns[image["id"]], key=lambda ann: ann["id"])  # preview the caption with the lowest id
    print(filtered / "val2017" / image["file_name"], caption["caption"], sep=" | ")
