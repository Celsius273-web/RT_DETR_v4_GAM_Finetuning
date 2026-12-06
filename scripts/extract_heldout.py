"""Turn the COCO eval.pth files of the held-out evaluation into small CSV files.

    python scripts/extract_heldout.py pretrained=PATH/eval.pth A=PATH/eval.pth ...

eval.pth is a pickle. Only load files you created yourself; this reader refuses
anything other than NumPy arrays and inert evaluator parameters.
"""
import csv
import io
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results" / "heldout_val1000"


class _Params:
    def __setstate__(self, state):
        self.__dict__.update(state)


class _Reader(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("numpy") or (module, name) in {
                ("collections", "OrderedDict"), ("_codecs", "encode")}:
            return super().find_class(module, name)
        if module.startswith(("pycocotools", "faster_coco_eval")) and name == "Params":
            return _Params
        if module == "datetime":
            return lambda *args: None
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def load(path):
    with zipfile.ZipFile(path) as z:
        member = next(n for n in z.namelist() if n.endswith("data.pkl"))
        return _Reader(io.BytesIO(z.read(member))).load()


def mean_pct(values):
    valid = values[values >= 0]
    return 100 * float(valid.mean()) if valid.size else float("nan")


rows, per_class, reference = [], {}, None
for arg in sys.argv[1:]:
    name, path = arg.split("=", 1)
    result = load(path)
    params = result["params"]
    ids = set(int(i) for i in params.imgIds)
    reference = reference or ids
    assert ids == reference, f"{name} was scored on different images"
    p = np.asarray(result["precision"])  # IoU, recall, class, area, max detections
    r = np.asarray(result["recall"])     # IoU, class, area, max detections
    rows.append(dict(
        model=name, images=len(ids),
        AP=mean_pct(p[:, :, :, 0, 2]), AP50=mean_pct(p[0, :, :, 0, 2]),
        AP75=mean_pct(p[5, :, :, 0, 2]), APs=mean_pct(p[:, :, :, 1, 2]),
        APm=mean_pct(p[:, :, :, 2, 2]), APl=mean_pct(p[:, :, :, 3, 2]),
        AR1=mean_pct(r[:, :, 0, 0]), AR10=mean_pct(r[:, :, 0, 1]),
        AR100=mean_pct(r[:, :, 0, 2]), ARs=mean_pct(r[:, :, 1, 2]),
        ARm=mean_pct(r[:, :, 2, 2]), ARl=mean_pct(r[:, :, 3, 2])))
    per_class[name] = [mean_pct(p[:, :, k, 0, 2]) for k in range(p.shape[2])]
    category_ids = [int(c) for c in params.catIds]

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "metrics.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows({k: round(v, 4) if isinstance(v, float) else v
                      for k, v in row.items()} for row in rows)
with open(OUT / "per_class_ap.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["category_id", *per_class])
    for k, category in enumerate(category_ids):
        writer.writerow([category, *(round(per_class[n][k], 4) for n in per_class)])
for row in rows:
    print({k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()})
