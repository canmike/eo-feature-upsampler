"""Literature upsamplers trained for frozen TerraMind (plan step 2.7; Part 2b package A, D41).

Each method keeps its authors' architecture, loss, training objective, optimizer and default
settings; their code in ``third_party/`` is imported unchanged. Ours are only the data and the
backbone:
- TerraMesh training tiles (step 2.1), TerraMind input S2 or S1+S2, S2 reduced to the D34 band
  sets as for our runs;
- the step 1.9 RGB image (ImageNet-normalized) wherever a method takes an image, so these
  methods are evaluated on the subsets with S2;
- training windows of 256 px (the largest multiple of TerraMind's 16-px patch inside a 264-px
  tile) where a method's own 448-px images do not fit.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from eoup.encoders.terramind import TerraMindEncoder
from eoup.upsamplers.model import rgb_guidance
from eoup.upsamplers.objectives import Batch, crop


class TrainedUpsampler(nn.Module):
    """Interface shared by the trained literature upsamplers.

    ``train=True`` also builds the modules used only during training (FeatUp's downsampler and
    uncertainty net); checkpoints keep them, inference loads without them.
    """

    name: str
    batch_size: int
    default_steps: int
    TRAIN_ONLY: tuple[str, ...] = ()

    def __init__(self, dim: int, train: bool = False):
        super().__init__()
        self.dim = dim

    def upsample(self, rgb_norm: torch.Tensor, feats: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        raise NotImplementedError

    def train_step(self, tm: TerraMindEncoder, b: Batch, gen: torch.Generator) -> dict[str, float]:
        """The method's own loss on one batch; calls ``backward``. Returns the loss terms."""
        raise NotImplementedError

    def make_optimizer(self) -> torch.optim.Optimizer:
        raise NotImplementedError

    def before_optimizer_step(self, step: int) -> None:
        """Hook between backward and the optimizer step (FeatUp clips its first 10 steps)."""

    @torch.no_grad()
    def forward(self, rgb_norm: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) ImageNet-normalized RGB, (B, D, h, w) patch features -> (B, D, H, W)."""
        return self.upsample(rgb_norm, feats, tuple(rgb_norm.shape[-2:])).float()


def random_window(b: Batch, size: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A random size x size window of every tile: S2, S1 (NaN -> 0) and the RGB guidance."""
    org = torch.randint(0, b.s2.shape[-1] - size + 1, (len(b), 2), generator=gen)
    s2 = crop(b.s2, org[:, 0], org[:, 1], size)
    s1 = crop(b.s1.nan_to_num(0.0), org[:, 0], org[:, 1], size)
    return s2, s1, rgb_guidance(s2, b.bands)


def resize_to(feats: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return feats if tuple(feats.shape[-2:]) == tuple(size) else F.interpolate(feats, size, mode="bilinear")
