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
sample_ids = Random(0).sample(image_ids, min(10, len(image_ids)))

for image in captions.loadImgs(sample_ids):
    print(filtered / "val2017" / image["file_name"])
    for ann in sorted(captions.imgToAnns[image["id"]], key=lambda ann: ann["id"]):
        print(f"  {ann['id']} | {ann['caption']}")
