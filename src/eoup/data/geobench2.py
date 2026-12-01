"""GEO-Bench-2 segmentation datasets (Part 2d, D52/D53), read in place from the tortilla files.

Each dataset lives in ``data/geobench2/<name>/`` as one or more ``*.tortilla`` files; GEO-Bench-2's
own splits are used (its "validation" is our "val"). A sample comes back as
``(s2, s1, label)`` in physical units (S2 reflectance x 1e4, S1 in dB; ``None`` when absent), with
our label codes (``IGNORE`` = not scored). One date per sample (single-date protocol); the date
rules read the image only, never the labels.

  fotw        Fields of The World. S2 RGB + NIR (stored R, G, B, NIR) at two dates ("windows" A
              and B): the window with the lower median blue reflectance (cloud/snow proxy).
              Labels: 0 background, 1 field, 2 field boundary; 3 "unknown" (presence-only
              countries) is ignored, as in FTW.
  kuro_siwo   Kuro Siwo. S1 VV, VH (linear power -> dB) of the post-flood acquisition. Labels:
              0 no water, 1 permanent water, 2 flood (the benchmark's classes, D52); 3 "no data"
              and pixels flagged in ``invalid_data`` (0 = invalid) are ignored. Missing S1 values
              (NaN) are filled with the band median and ignored.
  cloudsen12  CloudSEN12+. S2 L2A, 12 spectral bands (the 13th and 14th stored bands are AOT and
              WVP, dropped). Labels: 0 clear, 1 thick cloud, 2 thin cloud, 3 cloud shadow; pixels
              where every band is 0 (outside the scene) are ignored.
  pastis      PASTIS. S2 L2A time series (10 bands); one date: among the June-August dates with
              >= 99% valid pixels (every band > 0), the one with the lowest median blue
              reflectance; if none, the same rule over all dates; if still none, the date with the
              most valid pixels. Labels: 0 background, 1-18 crop types; 19 (void) is ignored, as
              are pixels invalid at the chosen date.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Callable

import h5py
import numpy as np
import tifffile

from eoup.data.tortilla import TortillaFile
from eoup.paths import DATA_ROOT

GEOBENCH2_ROOT = DATA_ROOT / "geobench2"
SPLIT_NAMES = {"train": "train", "val": "validation", "test": "test"}
IGNORE = -1
SUMMER_MONTHS = (6, 7, 8)
MIN_VALID = 0.99

Sample = tuple[np.ndarray | None, np.ndarray | None, np.ndarray]


def _tif(data: bytes) -> np.ndarray:
    """GeoTIFF bytes -> array with bands first, (C, H, W), or (H, W) for single-band files."""
    with tifffile.TiffFile(io.BytesIO(data)) as t:
        a = t.asarray()
    if a.ndim == 3 and a.shape[-1] < a.shape[0]:      # stored pixel-interleaved (H, W, C)
        a = np.moveaxis(a, -1, 0)
    return a


def _h5(data: bytes) -> np.ndarray:
    with h5py.File(io.BytesIO(data), "r") as f:
        return f["data"][()]


def remap(label: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    """Source codes -> ours (codes not in ``mapping`` become IGNORE)."""
    lut = np.full(256, IGNORE, dtype=np.int64)
    for src, dst in mapping.items():
        lut[src] = dst
    return lut[label.astype(np.int64).clip(0, 255)]


def to_db(power: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Linear backscatter (C, H, W) -> dB, and the mask of missing pixels (NaN or <= 0), filled
    with each band's median over the valid pixels."""
    missing = ~np.isfinite(power) | (power <= 0)
    db = 10 * np.log10(np.where(missing, 1.0, power))
    for c in range(len(db)):
        ok = ~missing[c]
        db[c][missing[c]] = np.median(db[c][ok]) if ok.any() else 0.0
    return db.astype(np.float32), missing.any(0)


def fotw_window(win_a: np.ndarray, win_b: np.ndarray, blue: int = 2) -> int:
    """0 (window A) or 1 (window B): the window with the lower median blue reflectance."""
    return int(np.median(win_b[blue]) < np.median(win_a[blue]))


def pastis_date(s2: np.ndarray, dates: np.ndarray, blue: int = 0) -> tuple[int, str]:
    """Index of the chosen date of a (T, C, H, W) series, and which rule chose it."""
    valid = (s2 > 0).all(1).mean((1, 2))                                 # (T,) valid-pixel fraction
    months = (np.asarray(dates) // 100) % 100
    blue_med = np.median(s2[:, blue].reshape(len(s2), -1), axis=1)
    for rule, ok in (("summer", np.isin(months, SUMMER_MONTHS) & (valid >= MIN_VALID)),
                     ("any_date", valid >= MIN_VALID)):
        if ok.any():
            idx = np.flatnonzero(ok)
            return int(idx[np.argmin(blue_med[idx])]), rule
    return int(np.argmax(valid)), "most_valid"


def _fotw(items: dict[str, bytes], meta) -> Sample:
    wins = [_tif(items["win_a"]).astype(np.float32), _tif(items["win_b"]).astype(np.float32)]
    s2 = wins[fotw_window(*wins)]
    return s2, None, remap(_tif(items["semantic_3class_mask"]), {0: 0, 1: 1, 2: 2})


def _kuro_siwo(items: dict[str, bytes], meta) -> Sample:
    s1, missing = to_db(_tif(items["post_event"]).astype(np.float32))
    label = remap(_tif(items["mask"]), {0: 0, 1: 1, 2: 2})
    label[(_tif(items["invalid_data"]) == 0) | missing] = IGNORE
    return None, s1, label


def _cloudsen12(items: dict[str, bytes], meta) -> Sample:
    s2 = _tif(items["s2l2a"])[:12].astype(np.float32)
    label = remap(_tif(items["target"]), {0: 0, 1: 1, 2: 2, 3: 3})
    label[(s2 == 0).all(0)] = IGNORE
    return s2, None, label


def _pastis(items: dict[str, bytes], meta) -> Sample:
    series = _h5(items["s2"])
    t, _ = pastis_date(series, meta["dates"])
    s2 = series[t].astype(np.float32)
    label = remap(_h5(items["semantic"])[0], {i: i for i in range(19)})
    label[~(s2 > 0).all(0)] = IGNORE
    return s2, None, label


@dataclass(frozen=True)
class Reader:
    files: str                                   # glob inside data/geobench2/<name>/
    read: Callable[[dict[str, bytes], object], Sample]


READERS = {
    "fotw": Reader("geobench_fotw.tortilla", _fotw),
    "kuro_siwo": Reader("geobench_kuro_siwo.tortilla", _kuro_siwo),
    "cloudsen12": Reader("geobench_cloudsen12.tortilla", _cloudsen12),
    "pastis": Reader("geobench_pastis.*.part.tortilla", _pastis),
}


class GeoBench2Split:
    """Samples of one GEO-Bench-2 dataset and split: ``(s2, s1, label)`` in physical units."""

    def __init__(self, dataset: str, split: str):
        self.dataset, self.reader = dataset, READERS[dataset]
        paths = sorted((GEOBENCH2_ROOT / dataset).glob(self.reader.files))
        if not paths:
            raise FileNotFoundError(f"no {self.reader.files} in {GEOBENCH2_ROOT / dataset}")
        self.file = TortillaFile(paths)
        self.rows = np.flatnonzero(self.file.index["tortilla:data_split"].to_numpy() == SPLIT_NAMES[split])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Sample:
        row = int(self.rows[index])
        return self.reader.read(self.file.items(row), self.file.index.iloc[row])
