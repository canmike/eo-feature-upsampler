"""GEO-Bench segmentation tasks (Part 2b package B, D42), read from the original zip files.

Each zip (``data/geobench/segmentation_v1.0/<name>.zip``) holds one HDF5 file per sample;
they are read in place, never extracted (inode rule). GEO-Bench's own splits are used
(``default_partition.json``; its "valid" is our "val").

Units and labels (docs/data.md):
- m-cashew-plant: S2 reflectance x 1e4, 12 L2A bands; B8A is a copy of B8 in the source and is
  dropped (left missing).
- m-SA-crop-type: the source stores S2 as 8-bit values (0-255, undocumented). They match
  reflectance x 255: the atmosphere-dominated bands B1 and B9 then agree with m-cashew-plant
  (ratio 41 and 40.8 vs 1e4/255 = 39.2) and so does the blue/NIR ratio (0.24 in both). The
  task's ``s2_scale`` (1e4/255) converts to reflectance x 1e4.
- Class 0 ("no data") and m-cashew-plant's "uncertain" are ignored; the other classes are
  renumbered from 0.
"""

from __future__ import annotations

import io
import json
import os
import zipfile

import h5py
import numpy as np

from eoup.paths import DATA_ROOT

GEOBENCH_ROOT = DATA_ROOT / "geobench" / "segmentation_v1.0"
SPLIT_NAMES = {"train": "train", "val": "valid", "test": "test"}
BAND_PREFIX = {"B1": "01 -", "B2": "02 -", "B3": "03 -", "B4": "04 -", "B5": "05 -", "B6": "06 -", "B7": "07 -",
               "B8": "08 -", "B8A": "08A -", "B9": "09 -", "B11": "11 -", "B12": "12 -"}
IGNORE = -1
# GEO-Bench class index -> ours (absent = ignored)
LABEL_MAPS = {
    "m-cashew-plant": {1: 0, 2: 1, 3: 2, 4: 3, 5: 4},       # 0 no data, 6 uncertain: ignored
    "m-SA-crop-type": {i: i - 1 for i in range(1, 10)},      # 0 no data: ignored
}


class GeoBenchSplit:
    """Samples of one GEO-Bench dataset and split: (S2 in physical units, label)."""

    def __init__(self, dataset: str, split: str, bands: tuple[str, ...]):
        self.dataset, self.bands = dataset, bands
        self.path = GEOBENCH_ROOT / f"{dataset}.zip"
        part = json.loads(self._zip.read(f"{dataset}/default_partition.json"))
        self.names = sorted(part[SPLIT_NAMES[split]])
        lut = np.full(256, IGNORE, dtype=np.int64)
        for src, dst in LABEL_MAPS[dataset].items():
            lut[src] = dst
        self._lut = lut

    @property
    def _zip(self) -> zipfile.ZipFile:
        """One handle per process: forked DataLoader workers must not share the parent's file offset."""
        if getattr(self, "_zip_pid", None) != os.getpid():
            self._zip_handle, self._zip_pid = zipfile.ZipFile(self.path), os.getpid()
        return self._zip_handle

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k not in ("_zip_handle", "_zip_pid")}

    def __len__(self) -> int:
        return len(self.names)

    def raw(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """(C, H, W) float32 bands as stored (``self.bands`` order), (H, W) GEO-Bench labels."""
        with h5py.File(io.BytesIO(self._zip.read(f"{self.dataset}/{self.names[index]}.hdf5")), "r") as f:
            keys = list(f.keys())
            s2 = np.stack([f[next(k for k in keys if k.startswith(BAND_PREFIX[b] + " "))][()]
                           for b in self.bands]).astype(np.float32)
            return s2, f["label"][()].astype(np.int64)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        s2, label = self.raw(index)
        return s2, self._lut[label.clip(0, 255)]
