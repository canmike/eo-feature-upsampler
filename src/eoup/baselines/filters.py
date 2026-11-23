"""Classical edge-aware refinement of upsampled scores (research plan step 1.11).

guided_filter: He et al. (2013), multi-channel guidance (RGB, or S1 VV/VH), applied to each
    channel of the bilinearly upsampled score map.
joint_bilateral_upsampling: Kopf et al. (2007). Each pixel averages the patch-level scores
    in a 5x5-patch neighbourhood, weighted by a spatial Gaussian (in patch units) times a
    range Gaussian on the guidance (pixel value vs. the patch's mean guidance).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _box(x: torch.Tensor, r: int) -> torch.Tensor:
    """Mean over a (2r+1)^2 window, normalized by the in-image pixel count at borders."""
    return F.avg_pool2d(x, 2 * r + 1, stride=1, padding=r, count_include_pad=False)


def _small_inverse(m: torch.Tensor) -> torch.Tensor:
    """Closed-form inverse of (..., G, G) matrices for G <= 3.

    Used instead of torch.linalg.solve, whose batched GPU solver corrupted memory on the
    ~400k tiny systems of a batch of 224x224 windows.
    """
    g = m.shape[-1]
    if g == 1:
        return 1.0 / m
    if g == 2:
        a, b, c, d = m[..., 0, 0], m[..., 0, 1], m[..., 1, 0], m[..., 1, 1]
        inv = torch.stack([torch.stack([d, -b], -1), torch.stack([-c, a], -1)], -2)
        return inv / (a * d - b * c)[..., None, None]
    if g == 3:
        cof = torch.empty_like(m)
        for i in range(3):
            for j in range(3):
                r = [k for k in range(3) if k != i]
                c = [k for k in range(3) if k != j]
                minor = m[..., r[0], c[0]] * m[..., r[1], c[1]] - m[..., r[0], c[1]] * m[..., r[1], c[0]]
                cof[..., i, j] = (-1) ** (i + j) * minor
        det = (m[..., 0, :] * cof[..., 0, :]).sum(-1)
        return cof.transpose(-1, -2) / det[..., None, None]
    raise ValueError(f"guidance with {g} channels is not supported")


def guided_filter(p: torch.Tensor, guide: torch.Tensor, r: int, eps: float) -> torch.Tensor:
    """p (B, K, H, W) input maps, guide (B, G, H, W) in [0, 1]; returns (B, K, H, W)."""
    b, g, h, w = guide.shape
    mean_i = _box(guide, r)                                     # (B, G, H, W)
    mean_p = _box(p, r)                                         # (B, K, H, W)
    ii = (guide[:, :, None] * guide[:, None]).flatten(1, 2)     # (B, G*G, H, W)
    cov_ii = _box(ii, r).view(b, g, g, h, w) - mean_i[:, :, None] * mean_i[:, None]
    ip = (guide[:, :, None] * p[:, None]).flatten(1, 2)         # (B, G*K, H, W)
    cov_ip = _box(ip, r).view(b, g, -1, h, w) - mean_i[:, :, None] * mean_p[:, None]
    sigma = cov_ii.permute(0, 3, 4, 1, 2) + eps * torch.eye(g, device=p.device)       # (B, H, W, G, G)
    a = _small_inverse(sigma) @ cov_ip.permute(0, 3, 4, 1, 2)                           # (B, H, W, G, K)
    a = a.permute(0, 3, 4, 1, 2)                                                        # (B, G, K, H, W)
    bias = mean_p - (a * mean_i[:, :, None]).sum(1)
    mean_a = _box(a.flatten(1, 2), r).view_as(a)
    mean_b = _box(bias, r)
    return (mean_a * guide[:, :, None]).sum(1) + mean_b


def joint_bilateral_upsampling(scores: torch.Tensor, guide: torch.Tensor, sigma_spatial: float,
                               sigma_range: float, radius: int = 2) -> torch.Tensor:
    """scores (B, K, h, w) patch-level, guide (B, G, H, W) in [0, 1] -> (B, K, H, W)."""
    b, k, h, w = scores.shape
    H, W = guide.shape[-2:]
    s = H // h
    guide_lr = F.avg_pool2d(guide, s)                           # (B, G, h, w) patch-mean guidance
    # Continuous position of each pixel centre on the patch grid, and its own patch.
    pos_y = (torch.arange(H, device=guide.device) + 0.5) / s - 0.5
    pos_x = (torch.arange(W, device=guide.device) + 0.5) / s - 0.5
    own_y = pos_y.round().clamp(0, h - 1).long()
    own_x = pos_x.round().clamp(0, w - 1).long()
    num = torch.zeros(b, k, H, W, device=scores.device)
    den = torch.zeros(b, 1, H, W, device=scores.device)
    for dy in range(-radius, radius + 1):
        qy = own_y + dy
        okay_y = (qy >= 0) & (qy < h)
        qy = qy.clamp(0, h - 1)
        for dx in range(-radius, radius + 1):
            qx = own_x + dx
            okay = okay_y[:, None] & ((qx >= 0) & (qx < w))[None]
            qx = qx.clamp(0, w - 1)
            d2 = (pos_y[:, None] - qy[:, None].float()) ** 2 + (pos_x[None] - qx[None].float()) ** 2
            spatial = torch.exp(-d2 / (2 * sigma_spatial ** 2)) * okay              # (H, W)
            g_q = guide_lr[:, :, qy][:, :, :, qx]                                     # (B, G, H, W)
            rng = torch.exp(-((guide - g_q) ** 2).sum(1, keepdim=True) / (2 * sigma_range ** 2))
            wgt = spatial * rng                                                       # (B, 1, H, W)
            num += wgt * scores[:, :, qy][:, :, :, qx]
            den += wgt
    return num / den.clamp(min=1e-12)
