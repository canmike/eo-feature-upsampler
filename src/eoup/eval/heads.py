"""Task heads and their training (research plan: Shared setup, head training; D8, D20).

All seeds of a head are trained together in one loop: each seed has its own initialization
(``torch.manual_seed(seed)``) and its own data order, and AdamW updates every parameter
independently, so this is exactly equivalent to separate runs, just faster.

Optimizer and schedule follow PANGAEA: AdamW, lr 1e-4, weight decay 0.05, batch 8 windows,
80 epochs, lr / 10 at 60% and 90% of the steps.
  - linear heads: trained on features at the sampled training pixels (D20), or on all
    pixels of full windows (``train_linear_heads_full``, bilinear only, to validate D20);
  - small conv head (step 1.12): two 3x3 conv layers (64 channels, ReLU) and a 1x1 output.
Regression heads are trained on standardized targets ((y - mean) / std of the training
labels) and the scaling is folded back into the head afterwards, so predictions are in the
target's units. Without it, AdamW at lr 1e-4 cannot move a linear head's bias to the target
mean (BioMassters: ~66 Mg/ha) within the schedule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class HeadConfig:
    epochs: int = 80
    batch: int = 8
    lr: float = 1e-4
    weight_decay: float = 0.05
    milestones: tuple[float, float] = (0.6, 0.9)


@dataclass
class LinearHeads:
    """S linear heads: weight (S, C, K), bias (S, K)."""

    weight: torch.Tensor
    bias: torch.Tensor

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) shared input -> (S, B, K, H, W)."""
        return torch.einsum("bchw,sck->sbkhw", x.float(), self.weight) + self.bias[:, None, :, None, None]

    def state(self) -> dict:
        return {"weight": self.weight.detach().cpu(), "bias": self.bias.detach().cpu()}

    def denormalized(self, mean: float, std: float) -> "LinearHeads":
        return LinearHeads(self.weight * std, self.bias * std + mean)


class GroupedConvHeads(nn.Module):
    """S small conv heads (step 1.12) evaluated in parallel with grouped convolutions."""

    def __init__(self, seeds: list[int], in_ch: int, out_ch: int, width: int = 64):
        super().__init__()
        s = len(seeds)
        self.s, self.out_ch = s, out_ch
        self.seeds, self.in_ch, self.width = list(seeds), in_ch, width
        self.c1 = nn.Conv2d(s * in_ch, s * width, 3, padding=1, groups=s)
        self.c2 = nn.Conv2d(s * width, s * width, 3, padding=1, groups=s)
        self.c3 = nn.Conv2d(s * width, s * out_ch, 1, groups=s)
        self.register_buffer("out_scale", torch.ones(()))   # set after training (regression)
        self.register_buffer("out_shift", torch.zeros(()))
        with torch.no_grad():  # per-seed init identical to a separately built ConvHead
            for i, seed in enumerate(seeds):
                torch.manual_seed(seed)
                for big, small in zip((self.c1, self.c2, self.c3),
                                      (nn.Conv2d(in_ch, width, 3), nn.Conv2d(width, width, 3), nn.Conv2d(width, out_ch, 1))):
                    o = small.out_channels
                    big.weight[i * o:(i + 1) * o] = small.weight
                    big.bias[i * o:(i + 1) * o] = small.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, S*in_ch, H, W) per-seed inputs stacked on channels -> (S, B, K, H, W)."""
        y = self.c3(F.relu(self.c2(F.relu(self.c1(x))))) * self.out_scale + self.out_shift
        return y.view(y.shape[0], self.s, self.out_ch, *y.shape[-2:]).transpose(0, 1)

    def shared(self, x: torch.Tensor) -> torch.Tensor:
        """Same input for every seed (validation): (B, in_ch, H, W) -> (S, B, K, H, W)."""
        return self(x.repeat(1, self.s, 1, 1))

    def checkpoint(self) -> dict:
        return {"seeds": self.seeds, "in_ch": self.in_ch, "out_ch": self.out_ch, "width": self.width,
                "state": {k: v.detach().cpu() for k, v in self.state_dict().items()}}

    @classmethod
    def from_checkpoint(cls, ckpt: dict) -> "GroupedConvHeads":
        heads = cls(ckpt["seeds"], ckpt["in_ch"], ckpt["out_ch"], ckpt["width"])
        heads.load_state_dict(ckpt["state"])
        return heads.eval()


def _seed_loss(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, kind: str,
               norm: tuple[float, float]) -> torch.Tensor:
    """Sum over seeds of each seed's mean loss. pred (S, B, ..., K), target/valid (S, B, ...)."""
    total = pred.new_zeros(())
    for s in range(pred.shape[0]):
        p, t = pred[s][valid[s]], target[s][valid[s]]
        if kind == "segmentation":
            total = total + F.cross_entropy(p.float(), t.long())
        else:
            total = total + F.mse_loss(p.float().squeeze(-1), (t.float() - norm[0]) / norm[1])
    return total


def target_norm(labels: torch.Tensor, valid: torch.Tensor, kind: str) -> tuple[float, float]:
    """(mean, std) of the training targets for regression; identity for segmentation."""
    if kind == "segmentation":
        return 0.0, 1.0
    v = labels[valid].float()
    return float(v.mean()), float(v.std())


class _SeedOrder:
    """Independent data order per seed: each epoch yields (S, B) index batches."""

    def __init__(self, n: int, seeds: list[int], batch: int, device):
        self.n, self.batch, self.device = n, batch, device
        self.gens = [torch.Generator().manual_seed(s) for s in seeds]

    def epoch(self) -> list[torch.Tensor]:
        perms = torch.stack([torch.randperm(self.n, generator=g) for g in self.gens])
        return list(perms.to(self.device).split(self.batch, dim=1))


def _schedule(params, cfg: HeadConfig, n: int):
    steps = cfg.epochs * ((n + cfg.batch - 1) // cfg.batch)
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(m * steps) for m in cfg.milestones], gamma=0.1)
    return opt, sched


def _init_linear(seeds: list[int], c: int, k: int, device) -> tuple[nn.Parameter, nn.Parameter]:
    ws, bs = [], []
    for seed in seeds:
        torch.manual_seed(seed)
        lin = nn.Linear(c, k)
        ws.append(lin.weight.T.detach())
        bs.append(lin.bias.detach())
    return nn.Parameter(torch.stack(ws).to(device)), nn.Parameter(torch.stack(bs).to(device))


def train_linear_heads(x: torch.Tensor, y: torch.Tensor, valid: torch.Tensor, out_dim: int, kind: str,
                       seeds: list[int], cfg: HeadConfig = HeadConfig()) -> LinearHeads:
    """Linear heads on per-pixel features. x (N, K_pix, C), y and valid (N, K_pix), on the GPU."""
    w, b = _init_linear(seeds, x.shape[-1], out_dim, x.device)
    opt, sched = _schedule([w, b], cfg, len(x))
    order = _SeedOrder(len(x), seeds, cfg.batch, x.device)
    norm = target_norm(y, valid, kind)
    for _ in range(cfg.epochs):
        for idx in order.epoch():
            pred = torch.einsum("sbpc,sck->sbpk", x[idx].float(), w) + b[:, None, None]
            loss = _seed_loss(pred, y[idx], valid[idx], kind, norm)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    return LinearHeads(w.detach(), b.detach()).denormalized(*norm)


def train_linear_heads_full(feats: torch.Tensor, labels: torch.Tensor, valid: torch.Tensor, out_dim: int, kind: str,
                            seeds: list[int], cfg: HeadConfig = HeadConfig()) -> LinearHeads:
    """Linear heads on bilinearly upsampled features using every pixel (D20 check).

    By linearity, head(bilinear(f)) = bilinear(head(f)), so the head runs on the 14x14
    patch features and its scores are upsampled. feats (N, C, h, w), labels/valid (N, H, W).
    """
    w, b = _init_linear(seeds, feats.shape[1], out_dim, feats.device)
    opt, sched = _schedule([w, b], cfg, len(feats))
    order = _SeedOrder(len(feats), seeds, cfg.batch, feats.device)
    s = len(seeds)
    norm = target_norm(labels, valid, kind)
    for _ in range(cfg.epochs):
        for idx in order.epoch():
            patch = torch.einsum("sbchw,sck->sbkhw", feats[idx].float(), w) + b[:, None, :, None, None]
            up = F.interpolate(patch.flatten(0, 1), size=labels.shape[-2:], mode="bilinear", align_corners=False)
            up = up.view(s, -1, out_dim, *labels.shape[-2:]).permute(0, 1, 3, 4, 2)
            loss = _seed_loss(up, labels[idx], valid[idx], kind, norm)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    return LinearHeads(w.detach(), b.detach()).denormalized(*norm)


def train_conv_heads(make_input: Callable[[torch.Tensor], torch.Tensor], labels: torch.Tensor, valid: torch.Tensor,
                     in_ch: int, out_dim: int, kind: str, seeds: list[int],
                     cfg: HeadConfig = HeadConfig()) -> GroupedConvHeads:
    """Small conv heads on full windows. ``make_input(idx)`` maps (B,) rows to (B, in_ch, H, W)."""
    heads = GroupedConvHeads(seeds, in_ch, out_dim).to(labels.device)
    opt, sched = _schedule(heads.parameters(), cfg, len(labels))
    order = _SeedOrder(len(labels), seeds, cfg.batch, labels.device)
    norm = target_norm(labels, valid, kind)
    for _ in range(cfg.epochs):
        for idx in order.epoch():
            x = torch.cat([make_input(idx[s]) for s in range(len(seeds))], dim=1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = heads(x).permute(0, 1, 3, 4, 2)
            loss = _seed_loss(pred, labels[idx], valid[idx], kind, norm)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    heads.out_scale.fill_(norm[1])
    heads.out_shift.fill_(norm[0])
    return heads.eval()
