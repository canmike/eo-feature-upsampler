"""Plan step 2.12(b) (Part 2c, D48): UPerNet with full-resolution features joined before its classifier.

PANGAEA's UPerNet fuses its feature pyramid at 1/4 resolution, applies a 1x1 classifier and
upsamples the class scores bilinearly to the label size. Here the fused map is upsampled
bilinearly first (the same thing, since the classifier is linear) and extra full-resolution
features are concatenated to it before the classifier:

  fusion="raw"    the subset's standardized raw bands (as raw-band concatenation, step 1.12)
  fusion="ours"   our frozen upsampler's features of the encoder's last layer (run C_base)

The output is UPerNet's own output plus a linear head on the extra features, trained jointly.
With the extra weights at zero it is exactly plain UPerNet (arm 1, PANGAEA's ``SegUPerNet``).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from pangaea.decoders.upernet import RegUPerNet, SegUPerNet

from eoup.eval.part1 import raw_bands, raw_channels
from eoup.upsamplers.model import load_upsampler, pack_guidance

LAST_LAYER = 11          # TerraMind v1 tiny and base have 12 blocks; our upsamplers read block 11


class _Fusion:
    """Shared set-up and extra features of the fusion decoders (mixed into PANGAEA's UPerNets)."""

    def _setup_fusion(self, fusion: str, upsampler: str) -> int:
        enc = self.encoder
        assert enc.output_layers[-1] == LAST_LAYER, enc.output_layers
        self.spec = enc.spec
        self.subset = "+".join(s for s, key in (("S1", "sar"), ("S2", "optical")) if key in enc.input_bands)
        self.fusion = fusion
        if fusion == "raw":
            return raw_channels(self.spec, self.subset)
        if fusion == "ours":
            self.upsampler = load_upsampler(upsampler).requires_grad_(False).eval()
            return enc.embed_dim
        raise ValueError(fusion)

    def train(self, mode: bool = True):
        super().train(mode)
        if getattr(self, "fusion", None) == "ours":
            self.upsampler.eval()            # frozen; PANGAEA calls model.train() every epoch
        return self

    def _extra(self, image: dict[str, torch.Tensor], last: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """(B, C_extra, H, W) features at the output resolution; ``image`` in PANGAEA's raw units."""
        s2 = image["optical"].float() * self.spec.s2_scale if "optical" in image else None
        s1 = image["sar"].float() if "sar" in image else None
        if self.fusion == "raw":
            return raw_bands(self.spec, self.subset, s2, s1)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            g = pack_guidance(s2, self.spec.s2_modality, self.spec.s2_bands, s1)
            return self.upsampler(g, last.float(), size).float()

    def _fused(self, img: dict[str, torch.Tensor], output_shape) -> torch.Tensor:
        image = {k: v[:, :, 0] if v.dim() == 5 else v for k, v in img.items()}
        with torch.no_grad():
            feats = self.encoder(image)
        size = tuple(output_shape) if output_shape is not None else tuple(image[next(iter(image))].shape[-2:])
        last = feats[-1]
        feat = self.dropout(self._forward_feature(self.neck(feats)))
        feat = F.interpolate(feat, size=size, mode="bilinear")
        return torch.cat([feat, self._extra(image, last, size)], 1)


class SegUPerNetFusion(_Fusion, SegUPerNet):
    def __init__(self, encoder, num_classes: int, finetune: bool, channels: int, fusion: str,
                 upsampler: str = "C_base", **kwargs):
        assert not finetune, "the encoder stays frozen"
        super().__init__(encoder=encoder, num_classes=num_classes, finetune=finetune, channels=channels, **kwargs)
        extra = self._setup_fusion(fusion, upsampler)
        self.model_name = f"UPerNet+{fusion}"
        self.conv_seg = nn.Conv2d(self.channels + extra, self.num_classes, kernel_size=1)

    def forward(self, img: dict[str, torch.Tensor], output_shape=None) -> torch.Tensor:
        return self.conv_seg(self._fused(img, output_shape))


class RegUPerNetFusion(_Fusion, RegUPerNet):
    def __init__(self, encoder, finetune: bool, channels: int, fusion: str, upsampler: str = "C_base", **kwargs):
        assert not finetune, "the encoder stays frozen"
        super().__init__(encoder=encoder, finetune=finetune, channels=channels, **kwargs)
        extra = self._setup_fusion(fusion, upsampler)
        self.model_name = f"Reg_UPerNet+{fusion}"
        self.conv_reg = nn.Conv2d(self.channels + extra, 1, kernel_size=1)

    def forward(self, img: dict[str, torch.Tensor], output_shape=None) -> torch.Tensor:
        return torch.relu(self.conv_reg(self._fused(img, output_shape)))
