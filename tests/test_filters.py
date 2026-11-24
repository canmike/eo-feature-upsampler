import torch

from eoup.baselines.filters import guided_filter, joint_bilateral_upsampling


def test_guided_filter_self_guided_preserves_image():
    g = torch.rand(1, 1, 64, 64)
    out = guided_filter(g.clone(), g, r=4, eps=1e-6)
    assert torch.allclose(out, g, atol=1e-3)


def test_guided_filter_constant_input():
    p = torch.full((2, 3, 32, 32), 0.7)
    out = guided_filter(p, torch.rand(2, 3, 32, 32), r=2, eps=1e-3)
    assert torch.allclose(out, p, atol=1e-5)


def test_jbu_constant_scores_and_edge():
    guide = torch.zeros(1, 3, 224, 224)
    guide[..., 112:] = 1.0  # vertical edge in the guidance at a patch border
    scores = torch.zeros(1, 1, 14, 14)
    scores[..., 7:] = 1.0  # patch-level step aligned with it
    out = joint_bilateral_upsampling(scores, guide, sigma_spatial=1.0, sigma_range=0.1)
    # Range weights stop the step from blurring across the edge.
    assert out[0, 0, :, :100].max() < 1e-3 and out[0, 0, :, 124:].min() > 1 - 1e-3
    const = joint_bilateral_upsampling(torch.full((1, 2, 14, 14), 3.0), guide, 1.0, 0.1)
    assert torch.allclose(const, torch.full_like(const, 3.0))


def test_small_inverse_matches_linalg():
    from eoup.baselines.filters import _small_inverse
    for g in (1, 2, 3):
        m = torch.randn(50, g, g, dtype=torch.float64)
        m = m @ m.transpose(-1, -2) + 0.1 * torch.eye(g, dtype=torch.float64)
        assert torch.allclose(_small_inverse(m), torch.linalg.inv(m), atol=1e-8)


def test_s1_guidance_batched_matches_per_chip():
    import numpy as np
    from eoup.data.rgb import s1_guidance
    rng = np.random.default_rng(0)
    s1 = rng.uniform(-40, 5, size=(5, 2, 8, 8)).astype(np.float32)
    batched = s1_guidance(s1)
    assert batched.shape == s1.shape and np.isfinite(batched).all()
    for i in range(len(s1)):
        np.testing.assert_array_equal(batched[i], s1_guidance(s1[i]))
    np.testing.assert_allclose(s1_guidance(np.array([[[-25.0]], [[-5.0]]])), [[[0.0]], [[1.0]]])
