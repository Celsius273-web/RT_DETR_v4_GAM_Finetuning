"""Download the first N images and annotations from finedet/coco2017 without pulling the whole dataset."""
import json
import os
import sys

from datasets import Image, load_dataset

# Defaults rebuild the training pool. For the held-out evaluation use:
#     python scripts/download_coco_subset.py validation 5000 coco_val
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "train"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 12_000
OUT = sys.argv[3] if len(sys.argv) > 3 else "coco_subset"
os.makedirs(f"{OUT}/images", exist_ok=True)

# streaming=True reads parquet shards lazily, so only about 5 of 48 shards (~2 GB) are fetched
ds = load_dataset("finedet/coco2017", split=SPLIT, streaming=True)
ds = ds.cast_column("image", Image(decode=False))  # raw JPEG bytes, no re-encoding

with open(f"{OUT}/annotations.jsonl", "w") as ann:
    for i, ex in enumerate(ds):
        if i >= N:
            break
        name = f"{i:06d}.jpg"
        with open(f"{OUT}/images/{name}", "wb") as f:
            f.write(ex["image"]["bytes"])
        ann.write(json.dumps({"file": name, "width": ex["width"],
                              "height": ex["height"], "objects": ex["objects"]}) + "\n")
        if (i + 1) % 500 == 0:
            print(f"{i + 1}/{N}")
print(f"Done -> {OUT}/")
