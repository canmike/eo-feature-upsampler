"""Frozen TerraMind v1 (tiny or base) through TerraTorch, with our input adapter (D6).

Inputs arrive in physical units with band names (S2: reflectance x 1e4, S1: dB). The adapter
places each band in TerraMind's band order for the chosen modality, standardizes with
TerraMind's pretraining mean and std, and leaves missing bands at 0. Because the patch
embedding has no bias, a zero band contributes nothing, which is exactly what TerraTorch's
band subsetting does. S1 and S2 tokens are merged by mean (TerraTorch's default).
"""

from __future__ import annotations

import os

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
# Encoder of the Part 1/2 pipeline (Part 2b package C): EOUP_ENCODER=base switches caches, run ids
# and records to TerraMind-base; tiny (the default) keeps every Part 1-2 path unchanged.
ENCODER = os.environ.get("EOUP_ENCODER", "tiny")
assert ENCODER in EMBED_DIM, f"EOUP_ENCODER must be one of {list(EMBED_DIM)}"
ENCODER_NAME = f"terramind_{ENCODER}"
RUN_SUFFIX = "" if ENCODER == "tiny" else f"_{ENCODER}"     # appended to run ids and file names


def standardize(x: torch.Tensor, modality: str, band_names: tuple[str, ...]) -> torch.Tensor:
    """(B, C, H, W) physical units -> (B, C_tm, H, W) in TerraMind's band order, standardized
    with its pretraining statistics; bands the input lacks stay 0."""
    mean = torch.tensor(v1_pretraining_mean[_STAT_KEY[modality]], device=x.device, dtype=x.dtype)
    std = torch.tensor(v1_pretraining_std[_STAT_KEY[modality]], device=x.device, dtype=x.dtype)
    out = x.new_zeros(x.shape[0], len(TM_BANDS[modality]), *x.shape[-2:])
    for i, band in enumerate(band_names):
        j = TM_BANDS[modality].index(band)
        out[:, j] = (x[:, i] - mean[j]) / std[j]
    return out


class TerraMindEncoder(nn.Module):
    """Frozen TerraMind returning patch feature maps (B, D, H/16, W/16)."""

    def __init__(self, size: str = "tiny", modalities: tuple[str, ...] = tuple(TM_BANDS)):
        super().__init__()
        self.size = size
        self.embed_dim = EMBED_DIM[size]
        self.model = BACKBONE_REGISTRY.build(f"terramind_v1_{size}", pretrained=True,
                                             modalities=list(modalities), merge_method="mean")
        self.model.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, inputs: dict[str, tuple[torch.Tensor, tuple[str, ...]]],
                layers: tuple[int, ...] = (-1,)) -> list[torch.Tensor]:
        """``inputs``: modality -> (tensor in physical units, band names). Returns one map per layer."""
        d = {mod: standardize(x.float(), mod, bands) for mod, (x, bands) in inputs.items()}
        b, _, h, w = next(iter(d.values())).shape
        tokens = self.model(d)
        return [tokens[i].transpose(1, 2).reshape(b, self.embed_dim, h // PATCH, w // PATCH) for i in layers]
