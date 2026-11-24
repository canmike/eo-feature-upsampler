"""Our upsampler (research plan, Part 2 "Model"): AnyUp with modality-specific input layers.

V1 (default): one input layer for S2 and one for S1, each a 1x1 convolution to AnyUp's 128
    channels (the shape of AnyUp's RGB input layer). Their outputs are averaged per pixel over
    the modalities that are valid there (no cloud, data present). Everything after the input
    layer is AnyUp unchanged.
V3: AnyUp's own RGB input layer on the step 1.9 RGB image (ImageNet-normalized).

The guidance for V1 is one packed tensor, so AnyUp's forward runs unchanged:
    channels 0-11  S2 in TerraMind's S2L2A band order, standardized; missing bands 0
    channels 12-13 S1 VV, VH, standardized
    channel 14     S2 valid (1/0), channel 15 S1 valid (1/0)
A missing band at 0 is the same as dropping it, because the input convolutions have no bias.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from anyup.model import AnyUp

from eoup.data.rgb import IMAGENET_MEAN, IMAGENET_STD, RGB_BANDS, RGB_MAX_DN
from eoup.encoders.terramind import TM_BANDS, standardize

S2_BANDS = TM_BANDS["S2L2A"]                 # the S2 input layer's 12 band slots
S1_BANDS = TM_BANDS["S1GRD"]
GUIDANCE_CHANNELS = len(S2_BANDS) + len(S1_BANDS) + 2
ANYUP_RGB = ("B4", "B3", "B2")               # AnyUp's R, G, B input channels


class ModalityInput(nn.Module):
    """Per-modality input layers, averaged per pixel over the valid modalities."""

    def __init__(self, dim: int = 128):
        super().__init__()
        self.s2 = nn.Conv2d(len(S2_BANDS), dim, 1, bias=False)
        self.s1 = nn.Conv2d(len(S1_BANDS), dim, 1, bias=False)

    def forward(self, g: torch.Tensor) -> torch.Tensor:
        n2 = len(S2_BANDS)
        s2, s1 = g[:, :n2], g[:, n2:n2 + len(S1_BANDS)]
        v2, v1 = g[:, -2:-1], g[:, -1:]
        return (self.s2(s2) * v2 + self.s1(s1) * v1) / (v2 + v1).clamp(min=1.0)


class EOUpsampler(nn.Module):
    """``forward(guidance, features, output_size)`` -> (B, D, H, W), each vector a weighted
    average of patch vectors (AnyUp's window attention)."""

    def __init__(self, variant: str = "V1"):
        super().__init__()
        assert variant in ("V1", "V3"), variant
        self.variant = variant
        self.anyup = AnyUp()                      # released configuration: qk_dim 128, 4 heads, window 0.1
        if variant == "V1":
            self.anyup.image_encoder[0] = ModalityInput(self.anyup.qk_dim)

    def forward(self, guidance: torch.Tensor, features: torch.Tensor,
                output_size: tuple[int, int] | None = None, q_chunk_size: int | None = None) -> torch.Tensor:
        return self.anyup(guidance, features, output_size, q_chunk_size=q_chunk_size)

    def init_from_anyup(self, state: dict[str, torch.Tensor]) -> None:
        """Run C: load released AnyUp weights. V1: the S2 layer copies AnyUp's RGB weights into
        B4, B3, B2 and is zero elsewhere; the S1 layer keeps its random initialization."""
        rgb = state["image_encoder.0.weight"]                                    # (128, 3, 1, 1)
        rest = {k: v for k, v in state.items() if not k.startswith("image_encoder.0.")}
        if self.variant == "V3":
            self.anyup.load_state_dict(state)
            return
        missing, unexpected = self.anyup.load_state_dict(rest, strict=False)
        assert not unexpected and all(k.startswith("image_encoder.0.") for k in missing), (missing, unexpected)
        w = torch.zeros_like(self.anyup.image_encoder[0].s2.weight)
        for c, band in enumerate(ANYUP_RGB):
            w[:, S2_BANDS.index(band)] = rgb[:, c]
        with torch.no_grad():
            self.anyup.image_encoder[0].s2.weight.copy_(w)


def pack_guidance(s2: torch.Tensor | None, s2_modality: str | None, s2_bands: tuple[str, ...],
                  s1: torch.Tensor | None, s2_valid: torch.Tensor | None = None) -> torch.Tensor:
    """Build V1 guidance from physical units. ``s2`` (B, C, H, W) reflectance x 1e4 with band
    names ``s2_bands`` (S2L2A or S2L1C; L1C bands are placed by name, B10 is dropped);
    ``s1`` (B, 2, H, W) VV, VH in dB; ``s2_valid`` (B, H, W) bool, e.g. not cloudy."""
    ref = s2 if s2 is not None else s1
    b, h, w = ref.shape[0], ref.shape[-2], ref.shape[-1]
    out = ref.new_zeros(b, GUIDANCE_CHANNELS, h, w, dtype=torch.float32)
    if s2 is not None:
        std = standardize(s2.float(), s2_modality, s2_bands)
        src = TM_BANDS[s2_modality]
        for j, band in enumerate(S2_BANDS):
            if band in s2_bands:
                out[:, j] = std[:, src.index(band)]
        out[:, -2] = 1.0 if s2_valid is None else s2_valid.float()
    if s1 is not None:
        out[:, len(S2_BANDS):len(S2_BANDS) + 2] = standardize(s1.float(), "S1GRD", S1_BANDS)
        out[:, -1] = torch.isfinite(s1).all(1).float()
        out[:, len(S2_BANDS):len(S2_BANDS) + 2] = out[:, len(S2_BANDS):len(S2_BANDS) + 2].nan_to_num(0.0)
    return out


def rgb_guidance(s2: torch.Tensor, s2_bands: tuple[str, ...]) -> torch.Tensor:
    """V3 guidance: the step 1.9 RGB image (B4, B3, B2 clipped to [0, 3000] DN, 8-bit levels),
    ImageNet-normalized. Same values as ``imagenet_normalize(s2_rgb_uint8(...))``."""
    rgb = s2[:, [s2_bands.index(b) for b in RGB_BANDS]].float()
    rgb = torch.round((rgb / RGB_MAX_DN).clamp(0, 1) * 255) / 255
    shape = (1, 3, 1, 1)
    return (rgb - IMAGENET_MEAN.view(shape).to(rgb.device)) / IMAGENET_STD.view(shape).to(rgb.device)


def load_upsampler(run_id: str, checkpoint: str = "last.pt") -> EOUpsampler:
    """A trained run from checkpoints/part2/<run_id>/, frozen, in eval mode."""
    from eoup.paths import CHECKPOINT_ROOT
    state = torch.load(CHECKPOINT_ROOT / "part2" / run_id / checkpoint, map_location="cpu", weights_only=False)
    model = EOUpsampler(state["variant"])
    model.load_state_dict(state["model"])
    return model.eval().requires_grad_(False)
