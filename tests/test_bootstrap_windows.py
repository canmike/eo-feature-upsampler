import numpy as np
import pytest
import torch

from eoup.data.windows import WINDOW, WindowMerger, axis_starts, pad_to_window, window_grid
from eoup.eval.bootstrap import bootstrap_gains, paired_bootstrap, resample_weights, resampled_scores


def _mean_metric(counts: np.ndarray) -> dict[str, float]:
    return {"mean": counts[0] / counts[1]}  # counts = [sum of scores, number of chips]


def test_bootstrap_interval_on_synthetic_gain():
    rng = np.random.default_rng(0)
    n = 400
    b = rng.normal(0.5, 0.1, n)
    a = b + 0.05 + rng.normal(0, 0.02, n)  # A better by 0.05 on every chip, with noise
    ca = np.stack([a, np.ones(n)], axis=1)[None]
    cb = np.stack([b, np.ones(n)], axis=1)[None]
    g = paired_bootstrap(ca, cb, _mean_metric, "mean", n_boot=500)
    assert g.mean == pytest.approx(0.05, abs=0.005)
    assert g.significant_positive
    # Interval width close to the analytic standard error of the paired difference.
    assert (g.hi - g.lo) / 3.92 == pytest.approx(0.02 / np.sqrt(n), rel=0.25)


def test_bootstrap_no_gain_interval_covers_zero():
    rng = np.random.default_rng(1)
    x = rng.normal(0.5, 0.1, (2, 300))
    ca = np.stack([x[0], np.ones(300)], axis=1)[None]
    cb = np.stack([x[1], np.ones(300)], axis=1)[None]
    g = paired_bootstrap(ca, cb, _mean_metric, "mean", n_boot=500)
    assert g.lo < 0 < g.hi


def test_resampled_scores_give_the_same_paired_gains():
    """The one-pass, all-metrics resampling (Part 2c tables) equals the per-metric bootstrap."""
    rng = np.random.default_rng(2)
    n = 50
    ca = np.stack([rng.normal(0.6, 0.1, (3, n)), np.ones((3, n))], axis=2)    # 3 seeds
    cb = np.stack([rng.normal(0.5, 0.1, (3, n)), np.ones((3, n))], axis=2)
    w = resample_weights(n, 200)
    gains = resampled_scores(ca, w, _mean_metric, ["mean"])[:, 0] - resampled_scores(cb, w, _mean_metric, ["mean"])[:, 0]
    np.testing.assert_allclose(gains, bootstrap_gains(ca, cb, _mean_metric, "mean", n_boot=200))


@pytest.mark.parametrize("length", [224, 240, 256, 496, 512, 764])
def test_val_windows_cover_every_pixel(length):
    starts = axis_starts(length, "val")
    covered = np.zeros(length, bool)
    for s in starts:
        covered[s:s + WINDOW] = True
    assert covered.all() and max(starts) + WINDOW == length


def test_train_windows():
    assert axis_starts(240, "train") == [8]  # one centred window
    assert axis_starts(512, "train") == [0, 288]
    assert len(window_grid(512, 512, "val")) == 9


def test_merger_averages_overlaps():
    merger = WindowMerger(1, 240, 240)
    for y, x in window_grid(240, 240, "val"):
        merger.add(torch.ones(1, WINDOW, WINDOW) * (y + x), y, x)
    out = merger.result()
    assert out[0, 0, 0] == 0 and out[0, -1, -1] == 32  # corners: one window each
    assert out[0, 100, 100] == pytest.approx((0 + 16 + 16 + 32) / 4)


def test_pad_to_window():
    a = np.zeros((3, 200, 230))
    assert pad_to_window(a, -1).shape == (3, 224, 230)
