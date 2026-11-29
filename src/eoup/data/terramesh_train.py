"""Training tiles for Part 2: the step 2.1 shards (data/terramesh_train/shards/*.tar).

Each shard holds ``<name>.s2l2a.zarr.zip`` and ``<name>.s1grd.zarr.zip`` per tile (264x264).
Every DataLoader worker reads its own shards in random order and yields one dict per tile:
    s2      (12, 264, 264) float32, S2L2A reflectance x 1e4, TerraMind band order
    s1      (2, 264, 264) float32, VV, VH in dB
    s2_ok   (264, 264) bool, False where SEnSeIv2 marks cloud, shadow or no data
    subset  0 = S1, 1 = S2, 2 = S1+S2, drawn uniformly from the subsets the tile allows
"""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

import fsspec
import numpy as np
import pandas as pd
import torch
import zarr
from torch.utils.data import IterableDataset, get_worker_info

from eoup.paths import DATA_ROOT

TRAIN_ROOT = DATA_ROOT / "terramesh_train"
SUBSETS = ("S1", "S2", "S1+S2")
S2_INVALID = (3, 4, 5, 6)


def _open(blob: bytes) -> zarr.Group:
    return zarr.open_consolidated(fsspec.filesystem("zip", fo=io.BytesIO(blob), block_size=None).get_mapper(""),
                                  mode="r")


def decode_tile(s2_blob: bytes, s1_blob: bytes) -> dict[str, np.ndarray]:
    g2, g1 = _open(s2_blob), _open(s1_blob)
    return {"s2": np.asarray(g2["bands"][...], dtype=np.float32)[0],
            "s1": np.asarray(g1["bands"][...], dtype=np.float32)[0],
            "s2_ok": ~np.isin(np.asarray(g2["cloud_mask"][...]).squeeze(), S2_INVALID)}


def allowed_subsets(row: pd.Series, need_s2: bool, only: tuple[int, ...] | None = None) -> list[int]:
    ok = [row.s1_ok, row.s2_ok, row.s1s2_ok]
    return [i for i in range(3) if ok[i] and (not need_s2 or i > 0) and (only is None or i in only)]


class TerraMeshTiles(IterableDataset):
    """Endless stream of training tiles. ``need_s2``: only subsets containing S2 (V3).
    ``subsets``: only these subsets (indices into ``SUBSETS``; Part 2b's S1-only run).
    ``limit``: use only the first ``limit`` tiles of the manifest (step 2.3 overfit test)."""

    def __init__(self, seed: int = 0, need_s2: bool = False, limit: int | None = None,
                 root: Path = TRAIN_ROOT, subsets: tuple[int, ...] | None = None):
        manifest = pd.read_parquet(root / "manifest.parquet")
        if limit is not None:
            manifest = manifest.iloc[:limit]
        self.rows = {z.replace(".zarr.zip", ""): r for z, r in zip(manifest.zarr, manifest.itertuples())}
        self.shards = sorted((root / "shards").glob("train_*.tar"))
        if limit is not None:
            self.shards = [root / "shards" / f"train_{p:03d}.tar" for p in sorted(manifest.part.unique())]
        self.seed, self.need_s2, self.only = seed, need_s2, subsets

    def _members(self, shard: Path) -> dict[str, dict[str, tarfile.TarInfo]]:
        out: dict[str, dict[str, tarfile.TarInfo]] = {}
        with tarfile.open(shard) as tar:
            for m in tar.getmembers():
                name, mod = m.name.split(".")[0], m.name.split(".")[1]
                if name in self.rows:
                    out.setdefault(name, {})[mod] = m
        return {k: v for k, v in out.items() if len(v) == 2}

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        rng = np.random.default_rng([self.seed, wid])
        mine = self.shards[wid::nw] or self.shards          # fewer shards than workers: share them
        while True:
            for shard in rng.permutation(mine):
                members = self._members(Path(shard))
                with open(shard, "rb") as f:
                    for name in rng.permutation(sorted(members)):
                        subsets = allowed_subsets(self.rows[name], self.need_s2, self.only)
                        if not subsets:
                            continue
                        blobs = {}
                        for mod, m in members[name].items():
                            f.seek(m.offset_data)
                            blobs[mod] = f.read(m.size)
                        tile = decode_tile(blobs["s2l2a"], blobs["s1grd"])
                        yield {"s2": torch.from_numpy(tile["s2"]), "s1": torch.from_numpy(tile["s1"]),
                               "s2_ok": torch.from_numpy(tile["s2_ok"]),
                               "subset": int(rng.choice(subsets))}
