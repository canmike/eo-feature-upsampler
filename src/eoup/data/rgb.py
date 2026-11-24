"""Guidance images for upsamplers and edge-aware filters (research plan step 1.9).

RGB: S2 B4, B3, B2 (reflectance x 1e4) clipped to [0, 3000] and scaled linearly to [0, 255]
(the plan's fallback, D18: TerraMind's own S2RGB is a per-scene linear stretch whose 255-level
lies between 2000 and 3250 DN for half of the scenes, so no per-chip rule reproduces it).
Released upsamplers then get the ImageNet-normalized version.
"""

from __future__ import annotations

import numpy as np
import torch

RGB_BANDS = ("B4", "B3", "B2")
RGB_MAX_DN = 3000.0
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406])
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225])
# S1 guidance when no S2 is present (filters only): dB clipped to these ranges, scaled to [0, 1].
S1_DB_RANGE = {"VV": (-25.0, 0.0), "VH": (-32.0, -5.0)}


def s2_rgb_uint8(s2: np.ndarray, band_names: tuple[str, ...]) -> np.ndarray:
    """(..., C, H, W) reflectance x 1e4 -> (..., 3, H, W) uint8 RGB."""
    idx = [band_names.index(b) for b in RGB_BANDS]
    rgb = np.clip(s2[..., idx, :, :] / RGB_MAX_DN, 0.0, 1.0) * 255.0
    return np.round(rgb).astype(np.uint8)


def imagenet_normalize(rgb_uint8: torch.Tensor) -> torch.Tensor:
    """(..., 3, H, W) uint8 -> float, normalized with ImageNet mean and std."""
    x = rgb_uint8.float() / 255.0
    shape = (3, 1, 1)
    return (x - IMAGENET_MEAN.view(shape).to(x.device)) / IMAGENET_STD.view(shape).to(x.device)


def s1_guidance(s1: np.ndarray) -> np.ndarray:
    """(..., 2, H, W) VV, VH in dB -> (..., 2, H, W) float32 in [0, 1]."""
    lo = np.array([S1_DB_RANGE[b][0] for b in ("VV", "VH")], dtype=np.float32)[:, None, None]
    hi = np.array([S1_DB_RANGE[b][1] for b in ("VV", "VH")], dtype=np.float32)[:, None, None]
    return np.clip((s1.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)
