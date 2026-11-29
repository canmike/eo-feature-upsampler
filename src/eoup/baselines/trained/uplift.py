"""UPLiFT (Walmer et al., CVPR 2026), trained for TerraMind with the authors' code.

Architecture: their DINOv3-S+/16 config (16-px patches; Local Attender of 17), with
TerraMind's feature dimension. Training (their ``train_uplift.py``): the window is resized to
256, 128 and 64 px and encoded at each size; at depth 1 the 128-px features are upsampled once
to 256-px features, at depth 2 the 64-px features twice (128 and 256), each step with the
image at the input size; L2 loss on every step. Adam, lr 1e-3, batch 32, one ImageNet epoch
(40,037 steps), fp32. Inference: 4 iterations (16x).
"""

from __future__ import annotations

import importlib
import math

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TVF
from omegaconf import OmegaConf

from eoup.baselines.trained.base import TrainedUpsampler, random_window, resize_to
from eoup.encoders.terramind import PATCH
from eoup.paths import THIRD_PARTY
from eoup.upsamplers.objectives import encode
from eoup.upsamplers.released import _repo_on_path

REPO = THIRD_PARTY / "UPLiFT"
CONFIG = REPO / "uplift" / "configs" / "uplift_dinov3-splus16.yaml"
WINDOW, DOWN_STEPS, INFERENCE_ITERS = 256, 2, 4
with _repo_on_path(REPO, ("uplift",)):
    _uplift = importlib.import_module("uplift.uplift")


class UPLiFTUpsampler(TrainedUpsampler):
    name, batch_size, default_steps = "uplift", 32, math.ceil(1_281_167 / 32)

    def __init__(self, dim: int, train: bool = False):
        super().__init__(dim, train)
        cfg = OmegaConf.load(CONFIG)
        assert cfg.backbone.patch == PATCH and cfg.train.down_steps == DOWN_STEPS
        self.model = _uplift.UPLiFT(dim, PATCH, cfg.uplift)

    def make_optimizer(self) -> torch.optim.Optimizer:
        return torch.optim.Adam(self.parameters(), lr=1e-3)

    def upsample(self, rgb_norm, feats, size):
        self.model.return_steps(False)
        self.model.enable_iterative(INFERENCE_ITERS)
        return resize_to(self.model(rgb_norm.float(), feats.float()), size)

    def train_step(self, tm, b, gen):
        s2, s1, img = random_window(b, WINDOW, gen)
        sizes = [WINDOW // 2 ** i for i in range(DOWN_STEPS + 1)]                 # 256, 128, 64
        images, feats = {}, {}
        with torch.no_grad():
            for s in sizes:
                rs = (lambda x: x) if s == WINDOW else (lambda x, s=s: TVF.resize(x, [s, s]))
                images[s] = rs(img)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    feats[s] = encode(tm, b, rs(s2), rs(s1)).float()
        self.model.return_steps(True)
        loss = 0.0
        for i in range(DOWN_STEPS):
            scale_in = WINDOW // 2 ** i // 2
            self.model.enable_iterative(i + 1)                                    # multi_step: True
            for out in self.model(images[scale_in], feats[scale_in]):
                loss = loss + F.mse_loss(out, feats[out.shape[2] * PATCH])
        loss.backward()
        return {"loss": float(loss)}
