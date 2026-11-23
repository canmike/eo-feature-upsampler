"""Step 1.2: TerraMesh training tiles near any evaluation chip (excluded from Part 2 training).

For every georeferenced chip of every split (footprints only: no labels are read), take its
bounding box in lon/lat, grow it by 5 km plus half the diagonal of a TerraMesh tile
(264 px x 10 m -> 1.87 km), and list every TerraMesh training tile whose centre falls inside.
Datasets without georeferencing are reported (MADOS, BioMassters).

    python scripts/step_1_2_terramesh_overlap.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import rasterio
from rasterio.warp import transform_bounds

from eoup.data.tasks import TASKS, _pangaea_dataset
from eoup.paths import DATA_ROOT, RESULTS_ROOT

BUFFER_KM = 5.0 + 0.5 * np.hypot(2.64, 2.64)
KM_PER_DEG = 111.32


def chip_files(task: str, split: str) -> list[str]:
    ds = _pangaea_dataset(TASKS[task], split)
    files = getattr(ds, "s2_image_list", None) or getattr(ds, "image_list", None)
    return [f[0] if isinstance(f, (list, tuple)) else f for f in files]


def footprints() -> pd.DataFrame:
    rows = []
    for task in TASKS:
        for split in ("train", "val", "test"):
            try:
                files = chip_files(task, split)
            except (TypeError, AttributeError):
                files = []
            for f in files:
                with rasterio.open(f) as src:
                    if src.crs is None or src.transform.is_identity or src.bounds.right - src.bounds.left == src.width:
                        continue  # not georeferenced
                    w, s, e, n = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
                rows.append({"task": task, "split": split, "file": f.split("/")[-1], "west": w, "south": s, "east": e, "north": n})
    return pd.DataFrame(rows)


def main() -> None:
    chips = footprints()
    print(chips.groupby(["task", "split"]).size().to_string())
    meta = pq.read_table(DATA_ROOT / "terramesh" / "train_metadata.parquet",
                         columns=["tar", "zarr", "sample_id", "center_lon", "center_lat"]).to_pandas()
    lon, lat = meta.center_lon.to_numpy(), meta.center_lat.to_numpy()
    order = np.argsort(lat)
    lat_sorted = lat[order]
    hits = {}
    for c in chips.itertuples():
        dlat = BUFFER_KM / KM_PER_DEG
        dlon = BUFFER_KM / (KM_PER_DEG * np.cos(np.radians(0.5 * (c.south + c.north))))
        lo, hi = np.searchsorted(lat_sorted, [c.south - dlat, c.north + dlat])
        cand = order[lo:hi]
        inside = cand[(lon[cand] >= c.west - dlon) & (lon[cand] <= c.east + dlon)]
        for i in inside:
            hits.setdefault(i, c.task)
    excl = meta.iloc[sorted(hits)].assign(near_task=[hits[i] for i in sorted(hits)])
    out = DATA_ROOT / "terramesh_exclude.parquet"
    excl.to_parquet(out, index=False)
    summary = excl.groupby("near_task").size().rename("excluded_tiles").reset_index()
    summary.loc[len(summary)] = ["total", len(excl)]
    summary["of_train_tiles"] = len(meta)
    summary.to_csv(RESULTS_ROOT / "step_1_2_summary.csv", index=False)
    chips.groupby(["task", "split"]).size().rename("georeferenced_chips").reset_index().to_csv(
        RESULTS_ROOT / "step_1_2_chips.csv", index=False)
    print(summary.to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
