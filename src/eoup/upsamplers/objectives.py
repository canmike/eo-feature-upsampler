"""Training objectives A and B (research plan, Part 2 "Training objectives").

Both use TerraMind-tiny's own features as targets, on unlabeled 264x264 TerraMesh tiles.
A batch carries physical units (``eoup.data.terramesh_train``); each sample has its own
modality subset, and TerraMind runs once per subset present in the batch.

Objective A (crop reconstruction): F = TM(x) for a 224 window x; T = TM(a 112 crop of x, corner
    on the 8-px grid, magnified 2x); the upsampler's 28x28 output over the crop region (14x14
    positions) must match T. Plus AnyUp's two consistency terms (weight 0.1 each): the output
    area-downsampled to 14x14 matches F, and the output under augmented guidance matches the
    output under clean guidance.
Objective B (shifted windows): F = TM(window at (0, 0)); T = TM(window at (dy, dx)), offsets in
    [0, 15], not both 0; the 224x224 output averaged over each shifted patch that lies fully
    inside the window must match T. Plus the input-consistency term (weight 0.1).
Loss: AnyUp's cosine + min-max MSE. Positions whose patch is more than half invalid S2 (cloud,
shadow, no data) are left out when the sample's TerraMind input includes S2.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from eoup.data.tasks import TASKS
from eoup.data.terramesh_train import SUBSETS
from eoup.encoders.terramind import TerraMindEncoder
from eoup.upsamplers.model import GUIDANCE_CHANNELS, S1_BANDS, S2_BANDS, EOUpsampler, pack_guidance, rgb_guidance

WINDOW, PATCH = 224, 16
CONSISTENCY_WEIGHT = 0.1
MIN_VALID = 0.5
# S2 band sets of the L2A evaluation datasets: training randomly reduces S2 to one of them (D34).
EVAL_BAND_SETS = sorted({TASKS[t].s2_bands for t in TASKS if TASKS[t].s2_modality == "S2L2A"})


def cosine_mse(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """AnyUp's Cosine_MSE on (N, D) vectors, with optional per-vector weights (N,):
    (1 - cos) + MSE after min-max normalizing both by the target vector's range."""
    pred, target = pred.float(), target.float()
    w = torch.ones(pred.shape[0], device=pred.device) if weight is None else weight.float()
    w = w / w.sum().clamp(min=1.0)
    cos = 1 - F.cosine_similarity(pred, target, dim=1)
    lo, hi = target.min(1, keepdim=True).values, target.max(1, keepdim=True).values
    mse = (((pred - lo) / (hi - lo + 1e-6) - (target - lo) / (hi - lo + 1e-6)) ** 2).mean(1)
    return (w * (cos + mse)).sum()


def _vectors(x: torch.Tensor) -> torch.Tensor:
    """(B, D, h, w) -> (B*h*w, D)."""
    return x.permute(0, 2, 3, 1).reshape(-1, x.shape[1])


def sample_band_set(gen: torch.Generator, p_all: float = 0.5) -> tuple[str, ...]:
    if torch.rand(1, generator=gen).item() < p_all:
        return S2_BANDS
    return EVAL_BAND_SETS[int(torch.randint(len(EVAL_BAND_SETS), (1,), generator=gen))]


class Batch:
    """A batch of tiles on the GPU, with its per-sample subsets and the S2 bands in use."""

    def __init__(self, raw: dict[str, torch.Tensor], bands: tuple[str, ...], device: torch.device):
        idx = [S2_BANDS.index(b) for b in bands]
        self.s2 = raw["s2"].to(device, non_blocking=True)[:, idx]
        self.s1 = raw["s1"].to(device, non_blocking=True)
        self.s2_ok = raw["s2_ok"].to(device, non_blocking=True)
        self.subset = raw["subset"].to(device)
        self.bands = bands
        self.has_s2 = self.subset >= 1
        self.has_s1 = self.subset != 1

    def __len__(self) -> int:
        return self.s2.shape[0]


def crop(x: torch.Tensor, ys: torch.Tensor, xs: torch.Tensor, size: int) -> torch.Tensor:
    """Per-sample crops of (B, ..., H, W) at offsets (ys, xs)."""
    return torch.stack([x[i, ..., int(y):int(y) + size, int(xx):int(xx) + size] for i, (y, xx) in enumerate(zip(ys, xs))])


def encode(tm: TerraMindEncoder, b: Batch, s2: torch.Tensor, s1: torch.Tensor) -> torch.Tensor:
    """TerraMind features (B, D, h, w), one call per modality subset in the batch."""
    out = None
    for k, name in enumerate(SUBSETS):
        sel = (b.subset == k).nonzero().squeeze(1)
        if not len(sel):
            continue
        inputs = {}
        if "S2" in name:
            inputs["S2L2A"] = (s2[sel], b.bands)
        if "S1" in name:
            inputs["S1GRD"] = (s1[sel].nan_to_num(0.0), S1_BANDS)
        f = tm(inputs)[0]
        if out is None:
            out = f.new_zeros(len(b), *f.shape[1:])
        out[sel] = f
    return out


def guidance(model: EOUpsampler, b: Batch, s2: torch.Tensor, s1: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
    """Guidance for the sample's own subset: V1 packs S2/S1 and their validity, V3 is RGB."""
    if model.variant == "V3":
        return rgb_guidance(s2, b.bands)
    g = pack_guidance(s2, "S2L2A", b.bands, s1, s2_valid=ok)
    g[:, -2] *= b.has_s2[:, None, None]
    g[:, -1] *= b.has_s1[:, None, None]
    return g


def patch_valid(b: Batch, ok: torch.Tensor, size: int) -> torch.Tensor:
    """(B, H/size, W/size) 1 where at most half the block is invalid S2, or S2 is not used."""
    frac = F.avg_pool2d(ok[:, None].float(), size)[:, 0]
    return ((frac >= MIN_VALID) | ~b.has_s2[:, None, None]).float()


def augment(g: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Guidance augmentation for the consistency term (multispectral stand-in for AnyUp's
    colour jitter, blur and noise): per-band gain and offset, Gaussian blur, Gaussian noise."""
    b = g.shape[0]
    n_img = g.shape[1] - 2 if g.shape[1] == GUIDANCE_CHANNELS else g.shape[1]      # keep validity channels
    dev = g.device
    out = g.clone()
    x = out[:, :n_img]
    gain = 1 + 0.2 * (torch.rand(b, n_img, 1, 1, generator=gen) - 0.5).to(dev)
    shift = 0.2 * (torch.rand(b, n_img, 1, 1, generator=gen) - 0.5).to(dev)
    x = x * gain + shift
    if torch.rand(1, generator=gen).item() < 0.35:
        sigma = 0.3 + 1.2 * torch.rand(1, generator=gen).item()
        k = torch.exp(-(torch.arange(5, device=dev) - 2.0) ** 2 / (2 * sigma ** 2))
        k = (k / k.sum()).to(x.dtype)
        x = F.conv2d(F.pad(x, (2, 2, 0, 0), mode="reflect"), k.view(1, 1, 1, 5).expand(x.shape[1], 1, 1, 5), groups=x.shape[1])
        x = F.conv2d(F.pad(x, (0, 0, 2, 2), mode="reflect"), k.view(1, 1, 5, 1).expand(x.shape[1], 1, 5, 1), groups=x.shape[1])
    if torch.rand(1, generator=gen).item() < 0.6:
        x = x + 0.1 * torch.randn(x.shape, generator=gen).to(dev)
    out[:, :n_img] = x
    return out


def objective_b(model: EOUpsampler, tm: TerraMindEncoder, b: Batch, gen: torch.Generator) -> dict[str, torch.Tensor]:
    n = len(b)
    zero = torch.zeros(n, dtype=torch.long)
    offs = torch.randint(0, 16, (n, 2), generator=gen)
    while (both := (offs == 0).all(1)).any():
        offs[both] = torch.randint(0, 16, (int(both.sum()), 2), generator=gen)
    s2_0, s1_0, ok_0 = (crop(t, zero, zero, WINDOW) for t in (b.s2, b.s1, b.s2_ok))
    s2_t, s1_t, ok_t = (crop(t, offs[:, 0], offs[:, 1], WINDOW) for t in (b.s2, b.s1, b.s2_ok))
    with torch.no_grad():
        f0, target = encode(tm, b, s2_0, s1_0), encode(tm, b, s2_t, s1_t)
    out = model(guidance(model, b, s2_0, s1_0, ok_0), f0, (WINDOW, WINDOW))
    w_t, w_0 = patch_valid(b, ok_t, PATCH), patch_valid(b, ok_0, PATCH)
    preds, targets, weights = [], [], []
    for i, (dy, dx) in enumerate(offs.tolist()):
        ny, nx = (WINDOW - dy) // PATCH, (WINDOW - dx) // PATCH
        region = out[i:i + 1, :, dy:dy + PATCH * ny, dx:dx + PATCH * nx]
        preds.append(_vectors(F.avg_pool2d(region.float(), PATCH)))
        targets.append(_vectors(target[i:i + 1, :, :ny, :nx]))
        weights.append(w_t[i, :ny, :nx].reshape(-1))
    main = cosine_mse(torch.cat(preds), torch.cat(targets), torch.cat(weights))
    down = cosine_mse(_vectors(F.avg_pool2d(out.float(), PATCH)), _vectors(f0), w_0.reshape(-1))
    return {"total": main + CONSISTENCY_WEIGHT * down, "main": main, "down": down}


def objective_a(model: EOUpsampler, tm: TerraMindEncoder, b: Batch, gen: torch.Generator) -> dict[str, torch.Tensor]:
    n, tile = len(b), b.s2.shape[-1]
    org = torch.randint(0, tile - WINDOW + 1, (n, 2), generator=gen)
    corner = 8 * torch.randint(0, (WINDOW // 2) // 8 + 1, (n, 2), generator=gen)       # 0, 8, ..., 112
    s2, s1, ok = (crop(t, org[:, 0], org[:, 1], WINDOW) for t in (b.s2, b.s1, b.s2_ok))
    half = WINDOW // 2

    def magnify(x: torch.Tensor) -> torch.Tensor:
        return F.interpolate(crop(x, corner[:, 0], corner[:, 1], half), size=(WINDOW, WINDOW), mode="bilinear",
                             align_corners=False)

    with torch.no_grad():
        f0, target = encode(tm, b, s2, s1), encode(tm, b, magnify(s2), magnify(s1.nan_to_num(0.0)))
    g = guidance(model, b, s2, s1, ok)
    out = model(g, f0, (WINDOW // 8, WINDOW // 8))                                        # 28x28, 8 px per position
    w_c, w_0 = patch_valid(b, ok, 8), patch_valid(b, ok, PATCH)
    preds, weights = [], []
    for i, (cy, cx) in enumerate((corner // 8).tolist()):
        preds.append(_vectors(out[i:i + 1, :, cy:cy + 14, cx:cx + 14]))
        weights.append(w_c[i, cy:cy + 14, cx:cx + 14].reshape(-1))
    main = cosine_mse(torch.cat(preds), _vectors(target), torch.cat(weights))
    down = cosine_mse(_vectors(F.adaptive_avg_pool2d(out.float(), f0.shape[-2:])), _vectors(f0), w_0.reshape(-1))
    with torch.no_grad():
        clean = model(g, f0, (WINDOW, WINDOW))
    aug = cosine_mse(_vectors(model(augment(g, gen), f0, (WINDOW, WINDOW))), _vectors(clean))
    return {"total": main + CONSISTENCY_WEIGHT * (down + aug), "main": main, "down": down, "aug": aug}


OBJECTIVES = {"A": objective_a, "B": objective_b}
