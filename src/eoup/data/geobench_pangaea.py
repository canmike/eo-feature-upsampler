"""GEO-Bench (Part 2b, D42) and GEO-Bench-2 (Part 2d, D52) tasks as PANGAEA datasets (UPerNet references).

Wraps ``eoup.data.geobench.GeoBenchSplit``: S2 as stored (the encoder adapter applies the task's
``s2_scale``), labels remapped (no-data ignored). Configs: ``configs/pangaea/dataset/<task>.yaml``.
"""

from __future__ import annotations

import torch
from pangaea.datasets.base import RawGeoFMDataset

from eoup.data.geobench import GeoBenchSplit


class GeoBenchPangaea(RawGeoFMDataset):
    def __init__(self, split: str, geobench: str, bands: dict[str, list[str]], allow_test: bool = False, **kwargs):
        super().__init__(split=split, bands=bands, **kwargs)
        self.data = GeoBenchSplit(geobench, split, tuple(bands["optical"]))

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> dict:
        s2, label = self.data[index]
        return {"image": {"optical": torch.from_numpy(s2).unsqueeze(1)},          # (C, T=1, H, W)
                "target": torch.from_numpy(label), "metadata": {}}

    @staticmethod
    def download(silent: bool = False) -> None:
        pass


class GeoBench2Pangaea(RawGeoFMDataset):
    """GEO-Bench-2 tasks (Part 2d, D52) as PANGAEA datasets: S2 and/or S1 as our reader returns them
    (S2 reflectance x 1e4, S1 in dB), single date, our label codes. Configs written by
    ``scripts/geobench2_configs.py``."""

    def __init__(self, split: str, geobench2: str, bands: dict[str, list[str]], allow_test: bool = False, **kwargs):
        super().__init__(split=split, bands=bands, **kwargs)
        from eoup.data.geobench2 import GeoBench2Split
        self.data = GeoBench2Split(geobench2, split)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> dict:
        s2, s1, label = self.data[index]
        image = {}
        if s2 is not None:
            image["optical"] = torch.from_numpy(s2).unsqueeze(1)                 # (C, T=1, H, W)
        if s1 is not None:
            image["sar"] = torch.from_numpy(s1).unsqueeze(1)
        return {"image": image, "target": torch.from_numpy(label), "metadata": {}}

    @staticmethod
    def download(silent: bool = False) -> None:
        pass
