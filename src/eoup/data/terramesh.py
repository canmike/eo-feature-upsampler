"""Read TerraMesh samples (264x264 tiles) from local validation shards.

Each shard is a tar of ``<sample>.zarr.zip`` files; the same sample name appears in the
shard of every modality. Decoding follows TerraMesh's own ``terramesh.py`` (zarr 2.18).
"""

from __future__ import annotations

import io
import tarfile
from dataclasses import dataclass
from pathlib import Path

import fsspec
import numpy as np
import zarr

from eoup.paths import DATA_ROOT

TERRAMESH_ROOT = DATA_ROOT / "terramesh"


@dataclass
class TerraMeshSample:
    name: str
    bands: dict[str, np.ndarray]  # modality -> (C, 264, 264) float32
    cloud_mask: np.ndarray | None  # (264, 264) SEnSeIv2 classes, from the S2 modality
    center_lat: float
    center_lon: float


def _decode(blob: bytes) -> zarr.Group:
    mapper = fsspec.filesystem("zip", fo=io.BytesIO(blob), block_size=None).get_mapper("")
    return zarr.open_consolidated(mapper, mode="r")


def read_samples(modalities: list[str], shard: str = "ssl4eos12_shard_000001", split: str = "val",
                 limit: int | None = None) -> list[TerraMeshSample]:
    """Read the first ``limit`` samples present in all ``modalities`` of one shard."""
    members: dict[str, dict[str, bytes]] = {}
    for mod in modalities:
        with tarfile.open(TERRAMESH_ROOT / split / mod / f"{shard}.tar") as tar:
            for m in tar.getmembers():
                if m.name.endswith(".zarr.zip"):
                    members.setdefault(m.name.removesuffix(".zarr.zip"), {})[mod] = tar.extractfile(m).read()
    names = sorted(n for n, d in members.items() if len(d) == len(modalities))[:limit]
    samples = []
    for name in names:
        bands, cloud, lat, lon = {}, None, np.nan, np.nan
        for mod in modalities:
            g = _decode(members[name][mod])
            arr = np.asarray(g["bands"][...], dtype=np.float32)
            bands[mod] = arr[0] if arr.ndim == 4 else arr  # drop the time axis
            if "cloud_mask" in g and cloud is None:
                cloud = np.asarray(g["cloud_mask"][...]).squeeze()
            lat = float(np.asarray(g["center_lat"][...]).ravel()[0])
            lon = float(np.asarray(g["center_lon"][...]).ravel()[0])
        samples.append(TerraMeshSample(name, bands, cloud, lat, lon))
    return samples
