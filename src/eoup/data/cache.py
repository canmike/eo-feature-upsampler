"""On-disk cache of the D3 windows (224 px; PASTIS 128 px, D53) for Part 1 (decisions D3 and D20).

One directory per task and split, holding a few large arrays (never one file per chip):
  windows.parquet        window_id, chip_index, chip_id, y0, x0, chip_h, chip_w, has_s2, has_s1
  labels.npy             (N, 224, 224) int16 (segmentation) / float32 (regression)
  s2.npy, s1.npy         (N, C, 224, 224) float16, physical units (reflectance x 1e4, dB)
  rgb.npy                (N, 3, 224, 224) uint8 guidance image (D18)
  feats_<subset>.npy     (N, D, g, g) float16 TerraMind last layer (S1, S2, S1S2); g = window / 16
  ctrl_index.npy         (N,) window whose RGB is the random-guidance control (other chip)
  pix_idx.npy            train only: (N, K) int32 flat indices of sampled valid pixels (-1 = none)
  up_<method>_<subset>.npy  train only: (N, K, 192) float16 upsampled features at pix_idx
  ua_params_shard*.npy   Upsample Anything kernels (4, g, g) per window, one file per shard
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from eoup.data.tasks import TASKS
from eoup.encoders.terramind import PATCH, RUN_SUFFIX
from eoup.paths import CACHE_ROOT

PART1_CACHE = Path(os.environ.get("EOUP_PART1_CACHE", CACHE_ROOT / f"part1{RUN_SUFFIX}"))  # override for smoke tests
SAMPLED_PIXELS = 2048


def subset_key(subset: str) -> str:
    return subset.replace("+", "")


class WindowCache:
    """Read/write access to one task/split cache directory."""

    def __init__(self, task: str, split: str, root: Path = PART1_CACHE):
        self.task, self.split = task, split
        self.dir = root / task / split
        self.window = TASKS[task].window
        self.grid = self.window // PATCH

    def path(self, name: str) -> Path:
        return self.dir / (name if "." in name else f"{name}.npy")

    def exists(self, name: str) -> bool:
        return self.path(name).exists()

    def save(self, name: str, array: np.ndarray) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path(name).with_suffix(".tmp.npy")
        np.save(tmp, array)
        tmp.rename(self.path(name))

    def load(self, name: str, mmap: bool = True) -> np.ndarray:
        return np.load(self.path(name), mmap_mode="r" if mmap else None)

    def create(self, name: str, shape: tuple[int, ...], dtype) -> np.memmap:
        """Zero-filled array on disk that several processes may fill (disjoint rows)."""
        self.dir.mkdir(parents=True, exist_ok=True)
        return np.lib.format.open_memmap(self.path(name), mode="w+", shape=shape, dtype=dtype)

    def open_rw(self, name: str) -> np.memmap:
        return np.load(self.path(name), mmap_mode="r+")

    def ua_params(self) -> np.ndarray:
        """Upsample Anything kernels of all windows, merged from the per-shard files."""
        params = np.zeros((len(self.windows), 4, self.grid, self.grid), np.float32)
        for f in sorted(self.dir.glob("ua_params_shard*.npy")):
            part = np.load(f, allow_pickle=True).item()
            params[part["rows"]] = part["params"]
        return params

    @property
    def windows(self) -> pd.DataFrame:
        return pd.read_parquet(self.path("windows.parquet"))

    def save_windows(self, df: pd.DataFrame) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        df.to_parquet(self.path("windows.parquet"), index=False)
