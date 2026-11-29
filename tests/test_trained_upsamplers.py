"""Trained literature upsamplers (step 2.7): output shapes, FeatUp's AdaptiveConv replacement,
checkpoint round trip. CPU only; training steps are checked by the GPU smoke job."""

import pytest
import torch

from eoup.baselines.trained import build, load_trained


@pytest.mark.parametrize("name", ["jafar", "featup", "uplift"])
def test_output_shape(name):
    torch.manual_seed(0)
    model = build(name, 192).eval()
    out = model(torch.randn(2, 3, 224, 224), torch.randn(2, 192, 14, 14))
    assert out.shape == (2, 192, 224, 224) and out.dtype == torch.float32 and torch.isfinite(out).all()


def test_adaptive_conv_matches_featup_cpp():
    """Our AdaptiveConv against FeatUp's C++ forward (adaptive_conv.cpp), transcribed loop by loop."""
    from eoup.baselines.trained.featup import AdaptiveConv
    torch.manual_seed(0)
    inp, filt = torch.randn(2, 3, 10, 12), torch.randn(2, 4, 6, 7, 7)
    B, C, _, _ = inp.shape
    _, H_out, W_out, I, J = filt.shape
    ref = torch.zeros(B, C, H_out, W_out)
    for b in range(B):
        for c in range(C):
            for h in range(H_out):
                for w in range(W_out):
                    for i in range(I):
                        for j in range(J):
                            ref[b, c, h, w] += filt[b, h, w, i, j] * inp[b, c, h + i, w + j]
    assert torch.allclose(AdaptiveConv.apply(inp, filt), ref, atol=1e-5)


def test_checkpoint_round_trip(tmp_path, monkeypatch):
    import eoup.baselines.trained as trained
    monkeypatch.setattr(trained, "CHECKPOINTS", tmp_path)
    model = build("jafar", 192, train=True)
    (tmp_path / "jafar").mkdir()
    torch.save({"method": "jafar", "dim": 192, "model": model.state_dict()}, tmp_path / "jafar" / "last.pt")
    loaded = load_trained("jafar")
    x, f = torch.randn(1, 3, 224, 224), torch.randn(1, 192, 14, 14)
    assert torch.allclose(loaded(x, f), model.eval()(x, f), atol=1e-6)
