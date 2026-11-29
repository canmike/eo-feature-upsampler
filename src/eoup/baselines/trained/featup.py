"""FeatUp, JBU variant (Fu et al., ICLR 2024), trained for TerraMind with the authors' code.

Training (their ``train_jbu_upsampler.py`` with ``configs/jbu_upsampler.yaml``): multi-view
reconstruction. The JBU stack upsamples LayerNorm-ed TerraMind features of a 224-px window;
for each of 5 jitters (reflect-pad 20, zoom up to 2x, flip) the jittered output is
downsampled by the learned attention downsampler and must match TerraMind's features of the
jittered input, under a 30-d random projection, with per-patch uncertainty (outlier
detection) and a CRF term (weight 0.001) on the first jitter. NAdam, lr 1e-3, batch 4,
gradient clipping during the first 10 steps; one epoch of COCO-Stuff (~29.6k steps), fp32.

Their ``AdaptiveConv`` is a compiled CUDA/C++ extension; ``AdaptiveConv`` below computes the
same sum in PyTorch (checked against their C++ reference in tests/test_trained_upsamplers.py).
"""

from __future__ import annotations

import importlib
import math
import sys
import types

import torch

from eoup.baselines.trained.base import TrainedUpsampler, random_window, resize_to
from eoup.paths import THIRD_PARTY
from eoup.upsamplers.objectives import encode

WINDOW = 224
REPO = THIRD_PARTY / "FeatUp"
N_JITTERS, MAX_PAD, MAX_ZOOM, RANDOM_PROJECTION, CRF_WEIGHT = 5, 20, 2, 30, 0.001
STEPS = math.ceil(118_287 / 4)          # one epoch of COCO-Stuff-164k train at batch 4


class AdaptiveConv:
    """out[b, c, h, w] = sum_ij input[b, c, h + i, w + j] * filters[b, h, w, i, j]
    (input reflect-padded by the radius), as their extension computes it."""

    @staticmethod
    def apply(inp: torch.Tensor, filters: torch.Tensor) -> torch.Tensor:
        _, h, w, k, _ = filters.shape
        out = 0
        for i in range(k):
            for j in range(k):
                out = out + inp[:, :, i:i + h, j:j + w] * filters[:, None, :, :, i, j]
        return out


def _import_featup() -> dict[str, types.ModuleType]:
    stub = types.ModuleType("featup.adaptive_conv_cuda.adaptive_conv")
    stub.AdaptiveConv = AdaptiveConv
    sys.modules["featup.adaptive_conv_cuda.adaptive_conv"] = stub
    if str(REPO) not in sys.path:
        sys.path.append(str(REPO))
    names = ("upsamplers", "downsamplers", "losses", "layers", "datasets.JitteredImage", "train_jbu_upsampler")
    return {n: importlib.import_module(f"featup.{n}") for n in names}


_fu = _import_featup()


class FeatUpJBU(TrainedUpsampler):
    name, batch_size, default_steps = "featup", 4, STEPS
    TRAIN_ONLY = ("downsampler.", "scale_net.")

    def __init__(self, dim: int, train: bool = False):
        super().__init__(dim, train)
        self.norm = _fu["layers"].ChannelNorm(dim).requires_grad_(False)   # part of their frozen "model"
        self.upsampler = _fu["upsamplers"].get_upsampler("jbu_stack", dim)
        if train:
            self.downsampler = _fu["downsamplers"].AttentionDownsampler(dim, 16, 14, blur_attn=True)
            self.scale_net = _fu["train_jbu_upsampler"].ScaleNet(dim)
            self.crf = _fu["losses"].SampledCRFLoss(alpha=.1, beta=.15, gamma=.005, w1=10.0, w2=3.0, shift=0.00,
                                                    n_samples=1000)

    def make_optimizer(self) -> torch.optim.Optimizer:
        params = [*self.downsampler.parameters(), *self.upsampler.parameters(), *self.scale_net.parameters()]
        return torch.optim.NAdam(params, lr=1e-3)

    def before_optimizer_step(self, step: int) -> None:
        if step < 10:
            params = [*self.downsampler.parameters(), *self.upsampler.parameters(), *self.scale_net.parameters()]
            torch.nn.utils.clip_grad_norm_(params, 1e-4)

    def upsample(self, rgb_norm, feats, size):
        return resize_to(self.upsampler(self.norm(feats.float()), rgb_norm.float()), size)

    def featurize(self, tm, b, s2, s1) -> torch.Tensor:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            f = encode(tm, b, s2, s1)
        return self.norm(f.float())

    def train_step(self, tm, b, gen):
        jit = _fu["datasets.JitteredImage"]
        s2, s1, img = random_window(b, WINDOW, gen)
        lr_feats = self.featurize(tm, b, s2, s1)
        rec_total, crf_total = 0.0, 0.0
        for i in range(N_JITTERS):
            hr_feats = self.upsampler(lr_feats, img)
            with torch.no_grad():
                params = jit.sample_transform(True, MAX_PAD, MAX_ZOOM, WINDOW, WINDOW)
                jit_img = jit.apply_jitter(img, MAX_PAD, params)
                lr_jit_feats = self.featurize(tm, b, jit.apply_jitter(s2, MAX_PAD, params),
                                              jit.apply_jitter(s1, MAX_PAD, params))
            proj = torch.randn(lr_feats.shape[0], lr_feats.shape[1], RANDOM_PROJECTION, device=lr_feats.device)
            proj /= proj.square().sum(1, keepdim=True).sqrt()
            project = lambda f: torch.einsum("bchw,bcd->bdhw", f, proj)  # noqa: E731
            hr_jit_feats = jit.apply_jitter(hr_feats, MAX_PAD, params)
            down_jit_feats = project(self.downsampler(hr_jit_feats, jit_img))
            scales = self.scale_net(lr_jit_feats)
            mse = (down_jit_feats - project(lr_jit_feats)).square()
            rec = ((1 / (2 * scales ** 2)) * mse + scales.log()).mean() / N_JITTERS
            loss = rec
            if i == 0:
                crf = self.crf(img, project(hr_jit_feats))
                loss = loss + CRF_WEIGHT * crf
                crf_total = float(crf)
            rec_total += float(rec)
            loss.backward()
        return {"loss": rec_total + CRF_WEIGHT * crf_total, "rec": rec_total, "crf": crf_total}
