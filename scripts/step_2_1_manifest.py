"""Step 2.1: select ~50k TerraMesh training tiles and repack them into compact shards.

    python scripts/step_2_1_manifest.py stats    # per-shard tile statistics (LULC + S1GRD)
    python scripts/step_2_1_manifest.py select   # balanced manifest
    python scripts/step_2_1_manifest.py pack     # S2L2A + S1GRD of the selected tiles -> data/terramesh_train/

Per tile (264x264, SSL4EO-S12, the only TerraMesh source with S1 GRD):
  - majority class of TerraMesh's LULC layer over the eight land classes (D33);
  - invalid S2 fraction: SEnSeIv2 thin/thick cloud, shadow or no data (from the LULC file,
    which carries the S2 cloud mask);
  - S1-S2 date gap from the timestamps inside the zarr files (the metadata is wrong, D32).
Allowed subsets: S1 always; S2 if <= 20% of its pixels are invalid; S1+S2 if both and the
gap is <= 7 days. Tiles near any evaluation chip (step 1.2) are dropped.
"""

from __future__ import annotations

import argparse
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from eoup.data.terramesh import TERRAMESH_ROOT, _decode
from eoup.paths import DATA_ROOT, RESULTS_ROOT

OUT = DATA_ROOT / "terramesh_train"
LULC_CLASSES = ["no_data", "water", "trees", "flooded_vegetation", "crops", "built", "bare", "snow_ice", "clouds",
                "rangeland"]
LAND = [1, 2, 3, 4, 5, 6, 7, 9]
S2_INVALID = (3, 4, 5, 6)              # thin cloud, thick cloud, cloud shadow, no data
MAX_S2_INVALID = 0.2                   # proposed in the plan (step 2.1)
MAX_GAP_DAYS = 7
N_TILES = 50_000
PART_SIZE = 1_000


def _time(g) -> pd.Timestamp:
    return pd.Timestamp(np.asarray(g["time"][...]).ravel()[0])


def shard_stats(shard: str) -> pd.DataFrame:
    rows = {}
    with tarfile.open(TERRAMESH_ROOT / "train" / "LULC" / shard) as tar:
        for m in tar:
            if not m.name.endswith(".zarr.zip"):
                continue
            g = _decode(tar.extractfile(m).read())
            counts = np.bincount(np.asarray(g["bands"][...]).ravel(), minlength=10)
            land = counts[LAND]
            cloud = np.asarray(g["cloud_mask"][...]).ravel()
            rows[m.name] = {"tar": shard, "zarr": m.name, "s2_time": _time(g),
                            "majority": LULC_CLASSES[LAND[int(land.argmax())]] if land.sum() else None,
                            "s2_invalid": float(np.isin(cloud, S2_INVALID).mean())}
    with tarfile.open(TERRAMESH_ROOT / "train" / "S1GRD" / shard) as tar:
        for m in tar:
            if m.name not in rows:
                continue
            g = _decode(tar.extractfile(m).read())
            s1 = np.asarray(g["bands"][...], dtype=np.float32)
            rows[m.name] |= {"s1_time": _time(g), "s1_valid": float((np.isfinite(s1) & (s1 != 0)).all(axis=(0, 1)).mean())}
    return pd.DataFrame(rows.values())


def stats(workers: int) -> None:
    shards = sorted(p.name for p in (TERRAMESH_ROOT / "train" / "LULC").glob("ssl4eos12_*.tar")
                    if (TERRAMESH_ROOT / "train" / "S1GRD" / p.name).exists())
    todo = [s for s in shards if not (OUT / "stats" / f"{s}.parquet").exists()]
    (OUT / "stats").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        for shard, df in zip(todo, pool.map(shard_stats, todo)):
            df.to_parquet(OUT / "stats" / f"{shard}.parquet")
            print(shard, len(df), flush=True)


def balanced_sample(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """About equal numbers per class: classes smaller than their share are taken whole and the
    remainder is split evenly among the others."""
    groups = {k: g.sample(frac=1.0, random_state=int(rng.integers(1 << 31))) for k, g in df.groupby("majority")}
    take, left = {}, n
    for k in sorted(groups, key=lambda k: len(groups[k])):
        take[k] = min(len(groups[k]), left // (len(groups) - len(take)))
        left -= take[k]
    return pd.concat([groups[k].iloc[:take[k]] for k in groups], ignore_index=True)


def select() -> None:
    df = pd.concat([pd.read_parquet(f) for f in sorted((OUT / "stats").glob("*.parquet"))], ignore_index=True)
    exclude = pd.read_parquet(DATA_ROOT / "terramesh_exclude.parquet", columns=["tar", "zarr"])
    n0 = len(df)
    df = df.merge(exclude.assign(excluded=True), on=["tar", "zarr"], how="left")
    df = df[df.excluded.isna()].drop(columns="excluded")
    n_excl = n0 - len(df)
    df["gap_days"] = (df.s2_time - df.s1_time).abs().dt.total_seconds() / 86400
    df["s1_ok"] = df.s1_valid >= 0.99
    df["s2_ok"] = df.s2_invalid <= MAX_S2_INVALID
    df["s1s2_ok"] = df.s1_ok & df.s2_ok & (df.gap_days <= MAX_GAP_DAYS)
    df = df[df.majority.notna() & (df.s1_ok | df.s2_ok)]
    rng = np.random.default_rng(0)
    sel = balanced_sample(df, N_TILES, rng)
    sel = sel.iloc[rng.permutation(len(sel))].reset_index(drop=True)
    sel["part"] = np.arange(len(sel)) // PART_SIZE
    OUT.mkdir(parents=True, exist_ok=True)
    sel.to_parquet(OUT / "manifest.parquet")
    sel.drop(columns=["s1_valid"]).to_parquet(RESULTS_ROOT / "step_2_1_manifest.parquet")
    summary = pd.DataFrame({"candidates": df.majority.value_counts(), "selected": sel.majority.value_counts()})
    summary.loc["total"] = summary.sum()
    summary.to_csv(RESULTS_ROOT / "step_2_1_summary.csv")
    print(f"{n0} tiles, {n_excl} excluded (step 1.2), {len(df)} usable, {len(sel)} selected")
    print(summary.to_string())
    print("allowed subsets (selected):", {k: int(sel[k].sum()) for k in ("s1_ok", "s2_ok", "s1s2_ok")})


def pack() -> None:
    sel = pd.read_parquet(OUT / "manifest.parquet")
    part_of = dict(zip(sel.zarr, sel.part))
    (OUT / "shards").mkdir(parents=True, exist_ok=True)
    writers = {p: tarfile.open(OUT / "shards" / f"train_{p:03d}.tar", "w") for p in sorted(sel.part.unique())}
    try:
        for shard in sorted(sel.tar.unique()):
            for mod in ("S2L2A", "S1GRD"):
                with tarfile.open(TERRAMESH_ROOT / "train" / mod / shard) as tar:
                    for m in tar:
                        if m.name in part_of:
                            m_out = tarfile.TarInfo(m.name.replace(".zarr.zip", f".{mod.lower()}.zarr.zip"))
                            m_out.size = m.size
                            writers[part_of[m.name]].addfile(m_out, tar.extractfile(m))
            print(shard, "packed", flush=True)
    finally:
        for w in writers.values():
            w.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["stats", "select", "pack"])
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    {"stats": lambda: stats(args.workers), "select": select, "pack": pack}[args.stage]()


if __name__ == "__main__":
    main()
