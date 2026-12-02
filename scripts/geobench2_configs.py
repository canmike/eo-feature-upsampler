"""Part 2d (D52): PANGAEA dataset configs for the GEO-Bench-2 tasks, ``configs/pangaea/dataset/gb2_<task>.yaml``.

Band statistics (mean, std, 1st/99th percentile as min/max) are computed in the units our reader
returns (S2 reflectance x 1e4, S1 dB) over every 10th training chip, valid pixels only; the class
distribution over the same chips (ignored pixels excluded). CPU only (login node).

    python scripts/geobench2_configs.py
"""

from __future__ import annotations

import numpy as np
import yaml

from eoup.data.geobench2 import GeoBench2Split
from eoup.data.tasks import TASKS, pangaea_dataset_name
from eoup.paths import PROJECT_ROOT

CLASSES = {
    "fotw": ["background", "field", "field boundary"],
    "kurosiwo": ["no water", "permanent water", "flood"],
    "cloudsen12": ["clear", "thick cloud", "thin cloud", "cloud shadow"],
    "pastis": ["background", "meadow", "soft winter wheat", "corn", "winter barley", "winter rapeseed",
               "spring barley", "sunflower", "grapevine", "beet", "winter triticale", "winter durum wheat",
               "fruits, vegetables, flowers", "potatoes", "leguminous fodder", "soybeans", "orchard",
               "mixed cereal", "sorghum"],
}
STEP = 10


def stats(task: str) -> dict:
    spec = TASKS[task]
    data = GeoBench2Split(spec.geobench2, "train")
    values: dict[str, list[np.ndarray]] = {"optical": [], "sar": []}
    hist = np.zeros(spec.num_classes, np.int64)
    for i in range(0, len(data), STEP):
        s2, s1, label = data[i]
        valid = label != spec.ignore_index
        hist += np.bincount(label[valid], minlength=spec.num_classes)
        for key, x in (("optical", s2), ("sar", s1)):
            if x is not None:
                values[key].append(x[:, valid])
    out = {"bands": {}, "data_mean": {}, "data_std": {}, "data_min": {}, "data_max": {}}
    names = {"optical": list(spec.s2_bands), "sar": ["VV", "VH"]}
    for key, parts in values.items():
        if not parts:
            continue
        x = np.concatenate(parts, axis=1).astype(np.float64)
        out["bands"][key] = names[key]
        out["data_mean"][key] = np.round(x.mean(1), 3).tolist()
        out["data_std"][key] = np.round(x.std(1), 3).tolist()
        out["data_min"][key] = np.round(np.percentile(x, 1, axis=1), 3).tolist()
        out["data_max"][key] = np.round(np.percentile(x, 99, axis=1), 3).tolist()
    out["distribution"] = np.round(hist / hist.sum(), 5).tolist()
    return out


def main() -> None:
    for task, spec in TASKS.items():
        if spec.geobench2 is None:
            continue
        s = stats(task)
        img = GeoBench2Split(spec.geobench2, "val")[0][2].shape[-1]
        cfg = {"_target_": "eoup.data.geobench_pangaea.GeoBench2Pangaea", "dataset_name": spec.geobench2,
               "geobench2": spec.geobench2, "root_path": "./data/geobench2", "download_url": "", "auto_download": False,
               "img_size": int(img), "multi_temporal": False, "multi_modal": len(s["bands"]) > 1,
               "ignore_index": spec.ignore_index, "num_classes": spec.num_classes, "classes": CLASSES[task],
               "distribution": s["distribution"], "bands": s["bands"], "data_mean": s["data_mean"],
               "data_std": s["data_std"], "data_min": s["data_min"], "data_max": s["data_max"]}
        assert len(CLASSES[task]) == spec.num_classes
        path = PROJECT_ROOT / "configs" / "pangaea" / "dataset" / f"{pangaea_dataset_name(task)}.yaml"
        header = (f"# GEO-Bench-2 {spec.geobench2} for PANGAEA (Part 2d, D52), written by scripts/geobench2_configs.py.\n"
                  f"# Stats in our reader's units over every {STEP}th training chip (valid pixels); min/max = 1st/99th pct.\n")
        path.write_text(header + yaml.safe_dump(cfg, sort_keys=False))
        print(f"{task}: {path}  distribution {s['distribution']}", flush=True)


if __name__ == "__main__":
    main()
