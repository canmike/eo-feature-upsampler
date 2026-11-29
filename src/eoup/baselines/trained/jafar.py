"""JAFAR (Couairon et al., NeurIPS 2025), trained for TerraMind with the authors' code.

Training (their ``train.py``): TerraMind features of a 256-px window are the target; the
input features come from the window downscaled by a random factor in [0.25, 0.5] (rounded to
the patch size); the guidance is the window's image at half resolution. Loss: their
cosine + min-max MSE. AdamW, lr 2e-4, weight decay 1e-5, batch 4, 100k steps, bf16.
"""

from __future__ import annotations

import importlib

import torch
import torch.nn.functional as F
from einops import rearrange

from eoup.baselines.trained.base import TrainedUpsampler, random_window
from eoup.encoders.terramind import PATCH
from eoup.paths import THIRD_PARTY
from eoup.upsamplers.objectives import encode
from eoup.upsamplers.released import _repo_on_path

WINDOW = 256

with _repo_on_path(THIRD_PARTY / "JAFAR", ("src", "utils")):
    _jafar = importlib.import_module("src.upsampler.jafar")
    _loss = importlib.import_module("src.loss")
    _img = importlib.import_module("utils.img")


class _JAFAR(_jafar.JAFAR):
    """The authors' JAFAR. ``forward`` is theirs, except that the coordinate grid is built on
    the input's device (theirs hard-codes "cuda")."""

    def forward(self, image, features, output_size):
        encoded = self.image_encoder(image)
        h = encoded.shape[-2]
        coords = _img.create_coordinate(encoded.shape[-2], encoded.shape[-1], device=image.device)
        encoded = rearrange(encoded, "b c h w -> b (h w) c")
        encoded = rearrange(self.rope(encoded, coords), "b (h w) c -> b c h w", h=h)
        out = self.upsample(encoded, features, output_size)
        return rearrange(out, "b (h w) c -> b c h w", h=output_size[0])


def round_to_nearest_multiple(value: float, multiple: int = PATCH) -> int:
    return multiple * round(value / multiple)


class JAFARUpsampler(TrainedUpsampler):
    name, batch_size, default_steps = "jafar", 4, 100_000

    def __init__(self, dim: int, train: bool = False):
        super().__init__(dim, train)
        self.model = _JAFAR(input_dim=3, qk_dim=128, v_dim=dim, feature_dim=dim, kernel_size=1, num_heads=4)
        self.criterion = _loss.Loss("cosine_mse", dim=dim)

    def make_optimizer(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(self.parameters(), lr=2e-4, betas=(0.9, 0.999), weight_decay=1e-5)

    def upsample(self, rgb_norm, feats, size):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=feats.is_cuda):
            return self.model(rgb_norm, feats, size)

    def train_step(self, tm, b, gen):
        s2, s1, img = random_window(b, WINDOW, gen)
        factor = 0.25 + 0.25 * torch.rand(1, generator=gen).item()          # cfg.ratio = "random"
        n = round_to_nearest_multiple(WINDOW * factor)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            hr = encode(tm, b, s2, s1)
            lr = encode(tm, b, F.interpolate(s2, size=(n, n), mode="bilinear"),
                        F.interpolate(s1, size=(n, n), mode="bilinear"))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = self.model(F.interpolate(img, scale_factor=0.5, mode="bilinear"), lr, tuple(hr.shape[-2:]))
            loss = self.criterion(pred, hr)["total"]
        loss.backward()
        return {"loss": float(loss)}
