"""Task registry: the PANGAEA datasets of the research plan, loaded chip by chip.

Each chip comes back in physical units with band names (S2 as reflectance x 1e4, S1 in dB);
encoder adapters (e.g. ``eoup.encoders.terramind``) map bands and standardize. Test splits
are refused unless ``allow_test=True`` (research plan: no test scoring before G2/G3).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Literal

import numpy as np
import torch
import yaml
from hydra.utils import get_class

from eoup.paths import DATA_ROOT, PANGAEA_ROOT, PROJECT_ROOT

Split = Literal["train", "val", "test"]
SUBSET_NAMES = ("S1", "S2", "S1+S2")


@dataclass(frozen=True)
class TaskSpec:
    """Static description of one benchmark task."""

    name: str
    kind: Literal["segmentation", "regression"]
    num_classes: int  # segmentation: classes scored (binary tasks use 2); regression: 1
    ignore_index: int
    main_class: int | None  # class whose IoU is reported separately (water, field, burn scar)
    s2_modality: str | None  # TerraMind modality the S2 bands map to: S2L1C or S2L2A
    s2_bands: tuple[str, ...]  # Sentinel-2 band names (B1..B12) of the channels we keep
    s2_channels: tuple[int, ...]  # their indices in the raw PANGAEA "optical" tensor
    s2_scale: float  # multiply raw values by this to get reflectance x 1e4
    s1_modality: str | None  # S1GRD or S1RTC (product recorded in docs/data.md)
    s1_channels: tuple[int, ...]  # indices of VV, VH in the raw PANGAEA "sar" tensor
    gsd_m: int
    subsets: tuple[str, ...] = field(default=("S2",))
    pangaea_overrides: tuple[tuple[str, object], ...] = ()  # applied to PANGAEA's dataset config
    geobench: str | None = None  # GEO-Bench dataset name: read by eoup.data.geobench instead of PANGAEA
    geobench2: str | None = None  # GEO-Bench-2 dataset name: read by eoup.data.geobench2 (Part 2d)
    window: int = 224  # window size in px (D3); PASTIS runs at its native 128 (D53)
    train_windows_per_chip: int | None = None  # keep this many (seeded random) of a chip's D3 train windows

    @property
    def classes(self) -> int:
        return self.num_classes


S2_ALL = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12")

TASKS: dict[str, TaskSpec] = {
    "sen1floods11": TaskSpec(
        name="sen1floods11", kind="segmentation", num_classes=2, ignore_index=-1, main_class=1,
        s2_modality="S2L1C", s2_bands=S2_ALL, s2_channels=tuple(range(13)), s2_scale=1.0,
        s1_modality="S1GRD", s1_channels=(0, 1), gsd_m=10, subsets=("S1", "S2", "S1+S2"),
    ),
    "ai4smallfarms": TaskSpec(
        name="ai4smallfarms", kind="segmentation", num_classes=2, ignore_index=-1, main_class=1,
        s2_modality="S2L2A", s2_bands=("B2", "B3", "B4", "B8"), s2_channels=(0, 1, 2, 3),
        s2_scale=1.0, s1_modality=None, s1_channels=(), gsd_m=10,
    ),
    "mados": TaskSpec(
        name="mados", kind="segmentation", num_classes=15, ignore_index=-1, main_class=None,
        s2_modality="S2L2A",
        s2_bands=("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"),
        s2_channels=tuple(range(11)), s2_scale=1e4, s1_modality=None, s1_channels=(), gsd_m=10,
    ),
    "hlsburnscars": TaskSpec(
        name="hlsburnscars", kind="segmentation", num_classes=2, ignore_index=-1, main_class=1,
        s2_modality="S2L2A", s2_bands=("B2", "B3", "B4", "B8A", "B11", "B12"),
        s2_channels=tuple(range(6)), s2_scale=1e4, s1_modality=None, s1_channels=(), gsd_m=30,
    ),
    "biomassters": TaskSpec(
        name="biomassters", kind="regression", num_classes=1, ignore_index=-1, main_class=None,
        s2_modality="S2L2A",
        s2_bands=("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"),
        s2_channels=tuple(range(10)),  # channel 10 is the cloud probability (CLP), dropped
        s2_scale=1.0, s1_modality="S1GRD", s1_channels=(0, 1),  # ascending VV, VH
        gsd_m=10, subsets=("S1", "S2", "S1+S2"),
        pangaea_overrides=(("multi_temporal", 1),),  # single date: PANGAEA's temp=6 (March)
    ),
    # GEO-Bench (Part 2b, D42): no-data class ignored, B8A of m-cashew-plant dropped (copy of B8)
    "cashew": TaskSpec(
        name="cashew", kind="segmentation", num_classes=5, ignore_index=-1, main_class=None,
        s2_modality="S2L2A", s2_bands=("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9", "B11", "B12"),
        s2_channels=(), s2_scale=1.0, s1_modality=None, s1_channels=(), gsd_m=10, geobench="m-cashew-plant",
    ),
    "sacrop": TaskSpec(
        name="sacrop", kind="segmentation", num_classes=9, ignore_index=-1, main_class=None,
        s2_modality="S2L2A",
        s2_bands=("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"),
        s2_channels=(), s2_scale=1e4 / 255, s1_modality=None, s1_channels=(), gsd_m=10, geobench="m-SA-crop-type",
    ),
    # GEO-Bench-2 (Part 2d, D52/D53): single date per chip, labels and units in eoup.data.geobench2
    "fotw": TaskSpec(
        name="fotw", kind="segmentation", num_classes=3, ignore_index=-1, main_class=2,   # field boundary
        s2_modality="S2L2A", s2_bands=("B4", "B3", "B2", "B8"), s2_channels=(), s2_scale=1.0,
        s1_modality=None, s1_channels=(), gsd_m=10, geobench2="fotw",
    ),
    "kurosiwo": TaskSpec(
        name="kurosiwo", kind="segmentation", num_classes=3, ignore_index=-1, main_class=2,  # flood
        s2_modality=None, s2_bands=(), s2_channels=(), s2_scale=1.0,
        s1_modality="S1GRD", s1_channels=(0, 1), gsd_m=10, subsets=("S1",), geobench2="kuro_siwo",
    ),
    "cloudsen12": TaskSpec(
        name="cloudsen12", kind="segmentation", num_classes=4, ignore_index=-1, main_class=None,
        s2_modality="S2L2A",
        s2_bands=("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"),
        s2_channels=(), s2_scale=1.0, s1_modality=None, s1_channels=(), gsd_m=10, geobench2="cloudsen12",
        train_windows_per_chip=1,
    ),
    "pastis": TaskSpec(
        name="pastis", kind="segmentation", num_classes=19, ignore_index=-1, main_class=None,
        s2_modality="S2L2A", s2_bands=("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"),
        s2_channels=(), s2_scale=1.0, s1_modality=None, s1_channels=(), gsd_m=10, geobench2="pastis", window=128,
    ),
}


@dataclass
class Chip:
    """One dataset sample in physical units. Arrays are (C, H, W) float32 / (H, W) labels."""

    chip_id: str
    label: np.ndarray  # int64 class map (segmentation) or float32 target (regression)
    s2: np.ndarray | None  # reflectance x 1e4, bands in spec.s2_bands order
    s1: np.ndarray | None  # dB, (VV, VH)

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self.label.shape)


def _pangaea_dataset(spec: TaskSpec, split: Split):
    cfg = yaml.safe_load((PANGAEA_ROOT / "configs" / "dataset" / f"{spec.name}.yaml").read_text())
    cls = get_class(cfg.pop("_target_"))
    cfg["root_path"] = str(dataset_root(spec.name))
    cfg["auto_download"] = False
    cfg.update(dict(spec.pangaea_overrides))
    return cls(split=split, **cfg)


def pangaea_dataset_name(task: str) -> str:
    """Hydra name of a task's PANGAEA dataset config. GEO-Bench-2 configs are prefixed ``gb2_``: PANGAEA's
    own config directory wins over ours on a name clash (its ``pastis.yaml`` reads the original PASTIS)."""
    return f"gb2_{task}" if TASKS[task].geobench2 else task


def pangaea_dataset_config(task: str) -> Path:
    """PANGAEA dataset config of a task: ours (configs/pangaea/dataset, GEO-Bench, GEO-Bench-2) or PANGAEA's."""
    name = pangaea_dataset_name(task)
    ours = PROJECT_ROOT / "configs" / "pangaea" / "dataset" / f"{name}.yaml"
    return ours if ours.exists() else PANGAEA_ROOT / "configs" / "dataset" / f"{name}.yaml"


def dataset_root(name: str) -> Path:
    """Where the raw dataset lives (layout expected by PANGAEA's loader)."""
    return DATA_ROOT / name


class TaskData:
    """Iterate over the chips of one task and split, in physical units."""

    def __init__(self, task: str, split: Split, allow_test: bool = False):
        if split == "test" and not allow_test:
            raise PermissionError("Test split is locked before G2/G3 (pass allow_test=True).")
        self.spec = TASKS[task]
        self.split = split
        if self.spec.geobench:
            from eoup.data.geobench import GeoBenchSplit
            self._ds = GeoBenchSplit(self.spec.geobench, split, self.spec.s2_bands)
        elif self.spec.geobench2:
            from eoup.data.geobench2 import GeoBench2Split
            self._ds = GeoBench2Split(self.spec.geobench2, split)
        else:
            self._ds = _pangaea_dataset(self.spec, split)

    def __len__(self) -> int:
        return len(self._ds)

    def chip_id(self, index: int) -> str:
        return f"{self.spec.name}/{self.split}/{index:05d}"

    def __getitem__(self, index: int) -> Chip:
        if self.spec.geobench:
            s2, label = self._ds[index]
            return Chip(chip_id=self.chip_id(index), label=label, s2=s2 * self.spec.s2_scale, s1=None)
        if self.spec.geobench2:
            s2, s1, label = self._ds[index]
            return Chip(chip_id=self.chip_id(index), label=label, s1=s1,
                        s2=None if s2 is None else s2 * self.spec.s2_scale)
        sample = self._ds[index]
        image = sample["image"]
        spec = self.spec
        s2 = s1 = None
        if spec.s2_modality is not None and "optical" in image:
            s2 = image["optical"][list(spec.s2_channels), 0].numpy().astype(np.float32) * spec.s2_scale
            if not np.any(s2):  # BioMassters: the month's S2 file is missing -> all zeros
                s2 = None
        if spec.s1_modality is not None and "sar" in image:
            s1 = image["sar"][list(spec.s1_channels), 0].numpy().astype(np.float32)
            if not np.any(s1):  # BioMassters: the month's S1 file is missing -> all zeros
                s1 = None
        label = sample["target"]
        label = label.numpy() if isinstance(label, torch.Tensor) else np.asarray(label)
        label = label.astype(np.float32 if spec.kind == "regression" else np.int64)
        return Chip(chip_id=self.chip_id(index), label=label, s2=s2, s1=s1)

    def __iter__(self) -> Iterator[Chip]:
        for i in range(len(self)):
            yield self[i]

    def labels(self) -> Iterator[tuple[str, np.ndarray]]:
        """Iterate over (chip_id, label) only; loads images too (PANGAEA has no label-only path)."""
        for i in range(len(self)):
            yield self.chip_id(i), self[i].label
