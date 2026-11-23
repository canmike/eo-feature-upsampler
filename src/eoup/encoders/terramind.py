"""Frozen TerraMind v1 (tiny or base) through TerraTorch, with our input adapter (D6).

Inputs arrive in physical units with band names (S2: reflectance x 1e4, S1: dB). The adapter
places each band in TerraMind's band order for the chosen modality, standardizes with
TerraMind's pretraining mean and std, and leaves missing bands at 0. Because the patch
embedding has no bias, a zero band contributes nothing, which is exactly what TerraTorch's
band subsetting does. S1 and S2 tokens are merged by mean (TerraTorch's default).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from terratorch.models.backbones.terramind.model.terramind_register import (
    v1_pretraining_mean,
    v1_pretraining_std,
)
from terratorch.registry import BACKBONE_REGISTRY

PATCH = 16
TM_BANDS = {
    "S2L2A": ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"),
    "S2L1C": ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12"),
    "S1GRD": ("VV", "VH"),
    "S1RTC": ("VV", "VH"),
}
_STAT_KEY = {"S2L2A": "untok_sen2l2a@224", "S2L1C": "untok_sen2l1c@224",
             "S1GRD": "untok_sen1grd@224", "S1RTC": "untok_sen1rtc@224"}
EMBED_DIM = {"tiny": 192, "base": 768}


class TerraMindEncoder(nn.Module):
    """Frozen TerraMind returning patch feature maps (B, D, H/16, W/16)."""

    def __init__(self, size: str = "tiny", modalities: tuple[str, ...] = tuple(TM_BANDS)):
        super().__init__()
        self.size = size
        self.embed_dim = EMBED_DIM[size]
        self.model = BACKBONE_REGISTRY.build(f"terramind_v1_{size}", pretrained=True,
                                             modalities=list(modalities), merge_method="mean")
        self.model.eval().requires_grad_(False)
        for mod in modalities:
            self.register_buffer(f"mean_{mod}", torch.tensor(v1_pretraining_mean[_STAT_KEY[mod]]).view(-1, 1, 1))
            self.register_buffer(f"std_{mod}", torch.tensor(v1_pretraining_std[_STAT_KEY[mod]]).view(-1, 1, 1))

    def standardize(self, x: torch.Tensor, modality: str, band_names: tuple[str, ...]) -> torch.Tensor:
        """(B, C, H, W) physical units -> (B, C_tm, H, W) standardized, missing bands = 0."""
        mean, std = getattr(self, f"mean_{modality}"), getattr(self, f"std_{modality}")
        out = x.new_zeros(x.shape[0], len(TM_BANDS[modality]), *x.shape[-2:])
        for i, band in enumerate(band_names):
            j = TM_BANDS[modality].index(band)
            out[:, j] = (x[:, i] - mean[j]) / std[j]
        return out

    @torch.no_grad()
    def forward(self, inputs: dict[str, tuple[torch.Tensor, tuple[str, ...]]],
                layers: tuple[int, ...] = (-1,)) -> list[torch.Tensor]:
        """``inputs``: modality -> (tensor in physical units, band names). Returns one map per layer."""
        d = {mod: self.standardize(x, mod, bands) for mod, (x, bands) in inputs.items()}
        b, _, h, w = next(iter(d.values())).shape
        tokens = self.model(d)
        return [tokens[i].transpose(1, 2).reshape(b, self.embed_dim, h // PATCH, w // PATCH) for i in layers]
