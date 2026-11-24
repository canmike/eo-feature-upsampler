"""Step 2.2: our upsampler's shapes, modality subsets, invalid-pixel handling and run C init."""

import numpy as np
import torch
from anyup.loss import Cosine_MSE

from eoup.data.rgb import imagenet_normalize, s2_rgb_uint8
from eoup.upsamplers.model import GUIDANCE_CHANNELS, S2_BANDS, EOUpsampler, ModalityInput, pack_guidance, rgb_guidance
from eoup.upsamplers.objectives import cosine_mse

torch.manual_seed(0)
B, H, D = 2, 64, 192


def _inputs():
    s2 = torch.rand(B, 12, H, H) * 3000
    s1 = -25 + 20 * torch.rand(B, 2, H, H)
    return s2, s1, torch.randn(B, D, H // 16, H // 16)


def test_output_shape_every_subset():
    model = EOUpsampler("V1").eval()
    s2, s1, feats = _inputs()
    for s2_in, s1_in in ((s2, None), (None, s1), (s2, s1)):
        g = pack_guidance(s2_in, "S2L2A", S2_BANDS, s1_in)
        assert g.shape == (B, GUIDANCE_CHANNELS, H, H)
        with torch.no_grad():
            assert model(g, feats).shape == (B, D, H, H)
            assert model(g, feats, (H // 8, H // 8)).shape == (B, D, H // 8, H // 8)


def test_invalid_pixels_excluded_from_average():
    layer = ModalityInput(16)
    s2, s1, _ = _inputs()
    valid = torch.ones(B, H, H, dtype=torch.bool)
    valid[:, :8] = False                                       # cloudy rows
    both = layer(pack_guidance(s2, "S2L2A", S2_BANDS, s1, s2_valid=valid))
    s1_only = layer(pack_guidance(None, None, (), s1))
    s2_only = layer(pack_guidance(s2, "S2L2A", S2_BANDS, None))
    torch.testing.assert_close(both[..., :8, :], s1_only[..., :8, :])          # cloudy: S1 alone
    torch.testing.assert_close(both[..., 8:, :], (s1_only + s2_only)[..., 8:, :] / 2)


def test_missing_band_equals_dropping_it():
    layer = ModalityInput(16)
    s2, _, _ = _inputs()
    sub = ("B2", "B3", "B4", "B8")
    idx = [S2_BANDS.index(b) for b in sub]
    g = pack_guidance(s2[:, idx], "S2L2A", sub, None)
    assert torch.all(g[:, [i for i in range(12) if i not in idx]] == 0)
    torch.testing.assert_close(layer(g), torch.einsum("oc,bchw->bohw", layer.s2.weight[:, idx, 0, 0], g[:, idx]))


def test_l1c_bands_placed_by_name():
    s2 = torch.rand(B, 13, H, H) * 3000
    from eoup.encoders.terramind import TM_BANDS
    g = pack_guidance(s2, "S2L1C", TM_BANDS["S2L1C"], None)
    assert torch.isfinite(g).all() and g[:, :12].abs().sum() > 0   # B10 dropped, the other 12 bands kept


def test_run_c_init_copies_rgb_weights():
    from anyup.model import AnyUp
    ref = AnyUp().state_dict()
    model = EOUpsampler("V1")
    model.init_from_anyup(ref)
    w = model.anyup.image_encoder[0].s2.weight
    for c, band in enumerate(("B4", "B3", "B2")):
        torch.testing.assert_close(w[:, S2_BANDS.index(band)], ref["image_encoder.0.weight"][:, c])
    assert w[:, [S2_BANDS.index(b) for b in ("B1", "B8", "B12")]].abs().sum() == 0
    torch.testing.assert_close(model.anyup.aggregation[0].weight, ref["aggregation.0.weight"])


def test_rgb_guidance_matches_part1_conversion():
    s2, _, _ = _inputs()
    ref = torch.stack([imagenet_normalize(torch.from_numpy(s2_rgb_uint8(x.numpy(), S2_BANDS))) for x in s2])
    torch.testing.assert_close(rgb_guidance(s2, S2_BANDS), ref, atol=1e-5, rtol=0)


def test_cosine_mse_matches_anyup():
    pred, target = torch.randn(2, D, 5, 5), torch.randn(2, D, 5, 5)
    flat = lambda x: x.permute(0, 2, 3, 1).reshape(-1, D)  # noqa: E731
    torch.testing.assert_close(cosine_mse(flat(pred), flat(target)), Cosine_MSE()(pred, target)["total"])
    w = torch.zeros(50)
    w[:10] = 1
    torch.testing.assert_close(cosine_mse(flat(pred), flat(target), w), cosine_mse(flat(pred)[:10], flat(target)[:10]))
    assert np.isclose(float(cosine_mse(flat(target), flat(target))), 0.0, atol=1e-5)
