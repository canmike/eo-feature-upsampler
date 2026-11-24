"""Step 2.3: objectives A and B run end to end on real TerraMesh tiles (CPU, 2 tiles)."""

import numpy as np
import pytest
import torch

from eoup.data.terramesh import read_samples
from eoup.encoders.terramind import TerraMindEncoder
from eoup.upsamplers.model import EOUpsampler
from eoup.upsamplers.objectives import OBJECTIVES, Batch, S2_BANDS, patch_valid


@pytest.fixture(scope="module")
def setup():
    samples = read_samples(["S2L2A", "S1GRD"], limit=2)
    raw = {"s2": torch.from_numpy(np.stack([s.bands["S2L2A"] for s in samples])),
           "s1": torch.from_numpy(np.stack([s.bands["S1GRD"] for s in samples])),
           "s2_ok": torch.ones(2, 264, 264, dtype=torch.bool),
           "subset": torch.tensor([1, 2])}                         # S2 and S1+S2
    return TerraMindEncoder("tiny", modalities=("S2L2A", "S1GRD")), raw


@pytest.mark.parametrize("name", ["A", "B"])
def test_objective_finite_with_gradients(setup, name):
    tm, raw = setup
    model = EOUpsampler("V1")
    gen = torch.Generator().manual_seed(0)
    losses = OBJECTIVES[name](model, tm, Batch(raw, S2_BANDS, torch.device("cpu")), gen)
    assert all(torch.isfinite(v) for v in losses.values()) and losses["total"] > 0
    losses["total"].backward()
    assert model.anyup.image_encoder[0].s2.weight.grad.abs().sum() > 0
    assert model.anyup.image_encoder[0].s1.weight.grad.abs().sum() > 0      # the S1+S2 sample


def test_band_subset_and_cloud_mask(setup):
    tm, raw = setup
    raw = dict(raw, s2_ok=raw["s2_ok"].clone())
    raw["s2_ok"][:, :128] = False                                   # top half cloudy
    b = Batch(raw, ("B2", "B3", "B4", "B8"), torch.device("cpu"))
    assert b.s2.shape[1] == 4
    w = patch_valid(b, b.s2_ok[:, :224, :224], 16)
    assert w[:, :8].sum() == 0 and w[:, 8:].all()
    losses = OBJECTIVES["B"](EOUpsampler("V1"), tm, b, torch.Generator().manual_seed(0))
    assert torch.isfinite(losses["total"])
