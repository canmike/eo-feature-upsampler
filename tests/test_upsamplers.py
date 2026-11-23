"""Correctness of the released-upsampler wrappers and the sampled-pixel cache (GPU tests)."""

import sys

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

sys.path.insert(0, "scripts")
from cache_upsampled import gather_pixels  # noqa: E402

from eoup.data.rgb import imagenet_normalize  # noqa: E402
from eoup.upsamplers.released import AnyUpUpsampler, NAFUpsampler, UpsampleAnything, _import_from_repo, bilinear  # noqa: E402
from eoup.paths import THIRD_PARTY  # noqa: E402


@pytest.fixture(scope="module")
def inputs():
    g = torch.Generator().manual_seed(0)
    rgb = (torch.rand(2, 3, 224, 224, generator=g) * 255).to(torch.uint8).cuda()
    feats = torch.randn(2, 192, 14, 14, generator=g).cuda()
    return rgb, feats


def test_gather_pixels_matches_indexing():
    up = torch.randn(2, 5, 224, 224).cuda()
    pix = torch.tensor([[0, 224 * 3 + 7, -1], [50175, 10, 20]]).cuda()
    out = gather_pixels(up, pix)
    assert torch.equal(out[0, 1], up[0, :, 3, 7])
    assert torch.equal(out[1, 0], up[1, :, 223, 223])
    assert torch.all(out[0, 2] == 0)


@pytest.mark.parametrize("cls,args", [(AnyUpUpsampler, ("paper",)), (AnyUpUpsampler, ("multi",)), (NAFUpsampler, ())])
def test_outputs_are_convex_combinations(inputs, cls, args):
    """Each output channel lies within the range of the input channel (weighted averages)."""
    rgb, feats = inputs
    up = cls(*args).cuda()(imagenet_normalize(rgb), feats)
    assert up.shape == (2, 192, 224, 224)
    lo, hi = feats.amin((2, 3), keepdim=True), feats.amax((2, 3), keepdim=True)
    assert torch.all(up >= lo - 1e-3) and torch.all(up <= hi + 1e-3)


def test_upsample_anything_matches_authors_function(inputs):
    """Our fit + apply reproduces the authors' UPA() on the same image."""
    rgb, feats = inputs
    mod = _import_from_repo(THIRD_PARTY / "Upsample-Anything_Pytorch", "src.upsample_anything")
    img = rgb[0].permute(1, 2, 0).cpu().numpy()
    torch.manual_seed(0)
    ref = mod.UPA(img, feats[:1]).float()
    ua = UpsampleAnything()
    params = ua.fit(rgb[:1].float() / 255, (14, 14))
    ours = ua.apply(params, rgb[:1].float() / 255, feats[:1])
    rel = (ours - ref).norm() / ref.norm()
    assert rel < 0.02, rel  # fp16 autocast + GPU nondeterminism over 51 Adam steps


def test_linear_head_commutes_with_bilinear(inputs):
    _, feats = inputs
    w = torch.randn(3, 192).cuda()
    a = torch.einsum("kc,bchw->bkhw", w, bilinear(feats, (224, 224)))
    b = bilinear(torch.einsum("kc,bchw->bkhw", w, feats), (224, 224))
    assert torch.allclose(a, b, atol=1e-4)
