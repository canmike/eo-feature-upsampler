"""Step 2.1: download a random subset of TerraMesh's SSL4EO-S12 training shards.

SSL4EO-S12 is the only TerraMesh source with S1 GRD (G0 item 5). Shards are chosen at random
(seed 0) and downloaded whole, for LULC (selection), S1GRD and S2L2A (training). Run on the
login node; `scripts/step_2_1_manifest.py` then selects and repacks the training tiles.

    python scripts/download_terramesh_train.py --shards 24 [--modalities LULC S1GRD S2L2A]
"""

from __future__ import annotations

import argparse
import subprocess

import numpy as np
import pyarrow.parquet as pq

from eoup.data.terramesh import TERRAMESH_ROOT

REPO = "ibm-esa-geospatial/TerraMesh"


def chosen_shards(n: int, seed: int = 0) -> list[str]:
    tars = pq.read_table(TERRAMESH_ROOT / "train_metadata.parquet", columns=["tar"]).column("tar").to_pandas()
    shards = sorted(t for t in tars.unique() if t.startswith("ssl4eos12_"))
    return sorted(np.random.default_rng(seed).choice(shards, size=n, replace=False).tolist())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shards", type=int, default=24)
    p.add_argument("--modalities", nargs="+", default=["LULC", "S1GRD", "S2L2A"])
    args = p.parse_args()
    shards = chosen_shards(args.shards)
    print("shards:", " ".join(shards), flush=True)
    for mod in args.modalities:
        files = [f"train/{mod}/{s}" for s in shards if not (TERRAMESH_ROOT / "train" / mod / s).exists()]
        print(f"{mod}: {len(files)} to download", flush=True)
        if files:
            subprocess.run(["hf", "download", REPO, "--repo-type", "dataset", "--local-dir", str(TERRAMESH_ROOT), *files],
                           check=True)


if __name__ == "__main__":
    main()
