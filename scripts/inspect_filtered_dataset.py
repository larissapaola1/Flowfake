"""inspect the filtered dataset by listing up to 10 photo paths and captions"""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from random import Random

from pycocotools.coco import COCO

filtered = Path("data/filtered/coco")
with redirect_stdout(StringIO()):  # keep coco's loading messages out of the preview
    captions = COCO(str(filtered / "annotations/captions_val2017.json"))
image_ids = sorted(captions.getImgIds())  # sort before sampling so seed 0 picks the same photos
print(f"Number of Images: {len(image_ids)}")
pilot_ids = Random(0).sample(image_ids, min(10, len(image_ids)))

for image in captions.loadImgs(pilot_ids):
    caption = min(captions.imgToAnns[image["id"]], key=lambda ann: ann["id"])  # pick the lowest caption id
    print(filtered / "val2017" / image["file_name"], caption["caption"], sep=" | ")
