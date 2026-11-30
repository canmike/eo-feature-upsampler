"""Upper bounds that need no upsampler (research plan steps 1.7 and 1.8).

Step 1.7: reduce labels to the 16x16 patch grid (class fractions or mean value), upsample
bilinearly to full resolution, and score. The gap to a perfect score is the error caused by
coarse resolution alone.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

PATCH = 16


def patch_class_fractions(label: torch.Tensor, num_classes: int, ignore_index: int,
                          patch: int = PATCH) -> torch.Tensor:
    """(H, W) labels -> (C, H/patch, W/patch) fraction of each class among valid pixels.

    Patches without valid pixels get all-zero fractions.
    """
    valid = label != ignore_index
    onehot = F.one_hot(label.clamp(min=0), num_classes).permute(2, 0, 1).float() * valid
    counts = F.avg_pool2d(onehot[None], patch)[0]
    total = counts.sum(0, keepdim=True)
    return torch.where(total > 0, counts / total.clamp(min=1e-12), torch.zeros_like(counts))


def patch_mean(target: torch.Tensor, valid: torch.Tensor, patch: int = PATCH) -> torch.Tensor:
    """(H, W) regression target -> (1, H/patch, W/patch) mean over valid pixels (0 if none)."""
    v = valid.float()
    s = F.avg_pool2d((target * v)[None, None], patch)[0]
    n = F.avg_pool2d(v[None, None], patch)[0]
    return torch.where(n > 0, s / n.clamp(min=1e-12), torch.zeros_like(s))


def nearest(patch_map: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Each patch value copied to its pixels (no upsampling), (C, h, w) -> (C, H, W)."""
    return F.interpolate(patch_map[None], size=size, mode="nearest")[0]


def bilinear(patch_map: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """The bilinear upsampling used throughout (align_corners=False), (C, h, w) -> (C, H, W)."""
    return F.interpolate(patch_map[None], size=size, mode="bilinear", align_corners=False)[0]
