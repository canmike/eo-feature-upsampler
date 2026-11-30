"""Released feature upsamplers used unchanged (steps 1.10 and 1.13), behind one interface.

Every upsampler maps (B, C, h, w) patch features plus a guidance image to (B, C, H, W).
AnyUp and NAF take the ImageNet-normalized RGB image; Upsample Anything takes RGB in [0, 1]
and first fits per-patch kernels to the image (``fit``), which can be cached and re-applied.

NAF and Upsample Anything both ship a top-level package called ``src``; they are imported
through ``_import_from_repo`` so the two never collide (and never shadow anything else).
"""

from __future__ import annotations

import importlib
import sys
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from eoup.paths import THIRD_PARTY, WEIGHTS_ROOT

CHECKPOINTS = WEIGHTS_ROOT / "torch" / "hub" / "checkpoints"


def _owned(name: str, packages: tuple[str, ...]) -> bool:
    return any(name == p or name.startswith(p + ".") for p in packages)


@contextmanager
def _repo_on_path(repo: Path, packages: tuple[str, ...] = ("src",)):
    """Import modules of a repo whose top-level packages (``src``, ``utils``, ...) have generic
    names, isolated from other repos with the same names."""
    stale = {k: sys.modules.pop(k) for k in list(sys.modules) if _owned(k, packages)}
    sys.path.insert(0, str(repo))
    try:
        yield
    finally:
        sys.path.remove(str(repo))
        for k in [k for k in sys.modules if _owned(k, packages)]:
            sys.modules.pop(k)
        sys.modules.update(stale)


def _import_from_repo(repo: Path, module: str, packages: tuple[str, ...] = ("src",)):
    with _repo_on_path(repo, packages):
        return importlib.import_module(module)


def bilinear(features: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """The bilinear baseline (align_corners=False), used everywhere in the project."""
    return F.interpolate(features, size=size, mode="bilinear", align_corners=False)


def nearest(features: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """No upsampling (Part 2c, E5): every pixel takes the vector of the patch it lies in."""
    return F.interpolate(features, size=size, mode="nearest")


class AnyUpUpsampler(nn.Module):
    """AnyUp (Wimmer et al., ICLR 2026), paper version (window attention, no NATTEN)."""

    FILES = {"paper": "anyup_paper.pth", "multi": "anyup_multi_backbone.pth"}

    def __init__(self, weights: str = "paper"):
        super().__init__()
        from anyup.model import AnyUp

        self.model = AnyUp()
        self.model.load_state_dict(torch.load(CHECKPOINTS / self.FILES[weights], map_location="cpu"))
        self.model.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, rgb_norm: torch.Tensor, features: torch.Tensor, q_chunk_size: int | None = None) -> torch.Tensor:
        return self.model(rgb_norm, features, q_chunk_size=q_chunk_size)


class NAFUpsampler(nn.Module):
    """NAF (Chambon et al., CVPR 2026). Values are split over 4 heads with separate weights."""

    def __init__(self):
        super().__init__()
        naf = _import_from_repo(THIRD_PARTY / "NAF", "src.model.naf")
        self.model = naf.NAF()
        self.model.load_state_dict(torch.load(CHECKPOINTS / "naf_release.pth", map_location="cpu"))
        self.model.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, rgb_norm: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        return self.model(rgb_norm, features, rgb_norm.shape[-2:])


class UpsampleAnything(nn.Module):
    """Upsample Anything (Seo et al., 2025), authors' code: per-image kernel fitting.

    ``fit`` reproduces the authors' ``UPA`` loop (Adam, lr 1e-1 with exponential decay, 51
    steps, fp16 autocast) on the image alone and returns the fitted kernel parameters
    (4 x h x w); ``apply`` upsamples features with them.
    """

    def __init__(self, steps: int = 50):
        super().__init__()
        self.steps = steps
        self._mod = _import_from_repo(THIRD_PARTY / "Upsample-Anything_Pytorch", "src.upsample_anything")

    def _model(self, h: int, w: int, scale: int, device) -> nn.Module:
        return self._mod.LearnablePixelwiseAnisoJBU_NoParent(h, w, scale=scale).to(device)

    def fit(self, rgb01: torch.Tensor, lr_size: tuple[int, int]) -> torch.Tensor:
        """rgb01: (1, 3, H, W) in [0, 1] -> parameters (4, h, w): sx, sy, theta, sr (raw)."""
        hr = rgb01.float()
        scale = hr.shape[-1] // lr_size[1]
        lr = F.interpolate(hr, scale_factor=1 / scale, mode="bicubic", align_corners=False)
        model = self._model(*lr_size, scale, hr.device).train()
        opt = torch.optim.Adam(model.parameters(), lr=1e-1)
        gamma = (1e-9 / 1e-1) ** (1.0 / 5100)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: gamma ** step)
        scaler = torch.amp.GradScaler("cuda")
        for _ in range(self.steps + 1):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = F.l1_loss(model(lr, hr), hr)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        return torch.cat([model.sx_raw, model.sy_raw, model.th_raw, model.sr_raw], dim=1)[0].detach()

    @torch.no_grad()
    def apply(self, params: torch.Tensor, rgb01: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """params (4, h, w), rgb01 (1, 3, H, W), features (1, C, h, w) -> (1, C, H, W)."""
        h, w = features.shape[-2:]
        model = self._model(h, w, rgb01.shape[-1] // w, features.device).eval()
        for p, value in zip([model.sx_raw, model.sy_raw, model.th_raw, model.sr_raw], params):
            p.copy_(value[None, None])
        with torch.autocast("cuda", dtype=torch.float16):
            return model(features, rgb01.float()).float()
