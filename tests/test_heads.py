import torch

from eoup.eval.heads import HeadConfig, train_linear_heads


def test_vectorized_seeds_equal_separate_runs():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(20, 16, 8, generator=g)
    y = torch.randint(0, 3, (20, 16), generator=g)
    valid = torch.rand(20, 16, generator=g) > 0.2
    cfg = HeadConfig(epochs=3, batch=4)
    both = train_linear_heads(x, y, valid, 3, "segmentation", [0, 1], cfg)
    alone = train_linear_heads(x, y, valid, 3, "segmentation", [1], cfg)
    assert torch.allclose(both.weight[1], alone.weight[0], atol=1e-6)
    assert torch.allclose(both.bias[1], alone.bias[0], atol=1e-6)
    assert not torch.allclose(both.weight[0], both.weight[1])
