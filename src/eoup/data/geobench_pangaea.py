"""GEO-Bench tasks as PANGAEA datasets (Part 2b package B: UPerNet/UNet references, D42).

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
