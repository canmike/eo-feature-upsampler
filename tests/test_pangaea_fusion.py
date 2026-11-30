"""Step 2.12(b) decoders (Part 2c, D48): UPerNet + extra full-resolution features before the classifier."""

import torch
import torch.nn as nn
from pangaea.decoders.upernet import RegUPerNet, SegUPerNet

from eoup.data.tasks import TASKS
from eoup.eval.pangaea_fusion import RegUPerNetFusion, SegUPerNetFusion


class FakeEncoder(nn.Module):
    """Stands in for TerraMindPangaea: four (B, D, H/16, W/16) maps from the optical input."""

    def __init__(self, task: str = "sen1floods11", dim: int = 8):
        super().__init__()
        self.spec = TASKS[task]
        self.input_bands = {"optical": list(self.spec.s2_bands), "sar": ["VV", "VH"]}
        self.output_layers, self.embed_dim, self.output_dim = [3, 5, 7, 11], dim, [dim] * 4
        self.pyramid_output = self.multi_temporal = False
        self.proj = nn.Conv2d(len(self.spec.s2_bands), dim, 16, stride=16)

    def forward(self, image):
        x = self.proj(image["optical"] / 1e4)
        return [x * (i + 1) for i in range(4)]


def _image(b: int = 2, size: int = 64):
    g = torch.Generator().manual_seed(0)
    spec = TASKS["sen1floods11"]
    return {"optical": 3000 * torch.rand(b, len(spec.s2_bands), 1, size, size, generator=g),
            "sar": -10 + torch.randn(b, 2, 1, size, size, generator=g)}


def test_raw_fusion_with_zero_extra_weights_equals_upernet():
    torch.manual_seed(0)
    enc = FakeEncoder()
    plain = SegUPerNet(encoder=enc, num_classes=2, finetune=False, channels=16).eval()
    fused = SegUPerNetFusion(encoder=enc, num_classes=2, finetune=False, channels=16, fusion="raw").eval()
    n_raw = len(enc.spec.s2_bands) + 2
    assert fused.conv_seg.in_channels == 16 + n_raw and fused.subset == "S1+S2"
    state = {k: v for k, v in plain.state_dict().items() if not k.startswith("conv_seg")}
    fused.load_state_dict(state, strict=False)
    with torch.no_grad():
        fused.conv_seg.weight.zero_()
        fused.conv_seg.weight[:, :16] = plain.conv_seg.weight
        fused.conv_seg.bias.copy_(plain.conv_seg.bias)
        img = _image()
        torch.testing.assert_close(fused(img, (64, 64)), plain(img, (64, 64)), rtol=1e-4, atol=1e-4)


def test_raw_fusion_regression_shape_and_extra_channels():
    enc = FakeEncoder()
    reg = RegUPerNetFusion(encoder=enc, finetune=False, channels=16, fusion="raw").eval()
    assert isinstance(reg, RegUPerNet) and reg.conv_reg.in_channels == 16 + len(enc.spec.s2_bands) + 2
    with torch.no_grad():
        out = reg(_image(), (64, 64))
    assert out.shape == (2, 1, 64, 64) and (out >= 0).all()
