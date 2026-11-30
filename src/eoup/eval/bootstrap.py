"""Paired bootstrap over chips (research plan, Shared setup: Statistics).

Resample the chips with replacement 1,000 times; on each resample recompute both methods'
dataset-level scores from their per-chip counts (averaged over seeds) and take the gain
A - B. Report the mean gain and the 2.5-97.5 percentile range; A beats B when the whole
range lies above zero (for error metrics such as RMSE, below zero means A is better).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

MetricFn = Callable[[np.ndarray], dict[str, float]]


@dataclass(frozen=True)
class Gain:
    metric: str
    score_a: float
    score_b: float
    mean: float
    lo: float
    hi: float

    @property
    def significant_positive(self) -> bool:
        return self.lo > 0

    @property
    def significant_negative(self) -> bool:
        return self.hi < 0


def _seed_mean_scores(counts: np.ndarray, weights: np.ndarray, metric_fn: MetricFn, metric: str) -> np.ndarray:
    """counts (S, n, K), weights (B, n) -> score per resample averaged over seeds, shape (B,)."""
    sums = np.einsum("bn,snk->bsk", weights, counts)
    return np.array([np.mean([metric_fn(sums[b, s])[metric] for s in range(sums.shape[1])])
                     for b in range(sums.shape[0])])


def resample_weights(n: int, n_boot: int = 1000, seed: int = 0) -> np.ndarray:
    """(n_boot, n) chip multiplicities of the bootstrap resamples. The same seed gives the same
    resamples, so scores of different methods on the same chips stay paired replicate by replicate."""
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(np.float64)


def resampled_scores(counts: np.ndarray, weights: np.ndarray, metric_fn: MetricFn, names: list[str]) -> np.ndarray:
    """Seed-mean scores of every metric in ``names`` on each resample: counts (S, n, K) -> (B, M).
    One pass per resample serves all metrics (Part 2c summary tables)."""
    sums = np.einsum("bn,snk->bsk", weights, np.atleast_3d(counts))
    out = np.empty((sums.shape[0], len(names)))
    for b in range(sums.shape[0]):
        per_seed = [metric_fn(sums[b, s]) for s in range(sums.shape[1])]
        out[b] = [np.mean([m[k] for m in per_seed]) for k in names]
    return out


def bootstrap_gains(counts_a: np.ndarray, counts_b: np.ndarray, metric_fn: MetricFn, metric: str,
                    n_boot: int = 1000, seed: int = 0) -> np.ndarray:
    """The (n_boot,) resampled gains A - B. The same seed gives the same chip resamples, so
    gains of different methods against one baseline stay paired replicate by replicate."""
    counts_a, counts_b = np.atleast_3d(counts_a), np.atleast_3d(counts_b)
    if counts_a.shape[1] != counts_b.shape[1]:
        raise ValueError("both methods must be scored on the same chips")
    weights = resample_weights(counts_a.shape[1], n_boot, seed)
    return _seed_mean_scores(counts_a, weights, metric_fn, metric) - _seed_mean_scores(counts_b, weights, metric_fn, metric)


def paired_bootstrap(counts_a: np.ndarray, counts_b: np.ndarray, metric_fn: MetricFn, metric: str,
                     n_boot: int = 1000, seed: int = 0) -> Gain:
    """Gain of method A over B. ``counts_*`` are (seeds, chips, K) on the same chip order."""
    counts_a, counts_b = np.atleast_3d(counts_a), np.atleast_3d(counts_b)
    gains = bootstrap_gains(counts_a, counts_b, metric_fn, metric, n_boot, seed)
    full = np.ones((1, counts_a.shape[1]))
    return Gain(metric=metric,
                score_a=float(_seed_mean_scores(counts_a, full, metric_fn, metric)[0]),
                score_b=float(_seed_mean_scores(counts_b, full, metric_fn, metric)[0]),
                mean=float(gains.mean()), lo=float(np.percentile(gains, 2.5)),
                hi=float(np.percentile(gains, 97.5)))
