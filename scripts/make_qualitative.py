"""Qualitative figure of the write-up: Sen1Floods11 test windows (S1+S2), chosen by a fixed rule
(random, seed 0, among windows with both water and land), not by look.

Per window: RGB guidance, label, linear-head predictions (seed 0) on bilinear, AnyUp (paper) and
our features, and the first three principal components of bilinear vs our features.
CPU is enough (a few windows):

    EOUP_DEVICE=cpu python scripts/make_qualitative.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from eoup.eval.head_runs import linear_predictor, load_linear_heads  # noqa: E402
from eoup.eval.part1 import FeatureSource, ValSet, subset_rows  # noqa: E402
from eoup.paths import PROJECT_ROOT  # noqa: E402

TASK, SUBSET, N = "sen1floods11", "S1+S2", 3
OUT = PROJECT_ROOT / "docs" / "paper" / "figures"
METHODS = [("bilinear", "Bilinear"), ("anyup_paper", "AnyUp (paper)"), ("ours_A", "Ours")]
WATER, LAND, IGNORE = np.array([42, 120, 214]) / 255, np.array([226, 223, 214]) / 255, np.array([1.0, 1.0, 1.0])


def label_rgb(y: np.ndarray) -> np.ndarray:
    out = np.where(y[..., None] == 1, WATER, LAND)
    return np.where(y[..., None] < 0, IGNORE, out)


def pca_rgb(f: torch.Tensor, basis: torch.Tensor, mean: torch.Tensor, lo, hi) -> np.ndarray:
    """(D, H, W) features projected on a shared 3-component basis, scaled to [0, 1]."""
    x = (f.flatten(1).T - mean) @ basis
    return ((x - lo) / (hi - lo)).clamp(0, 1).reshape(*f.shape[1:], 3).numpy()


@torch.no_grad()
def main() -> None:
    data = ValSet(TASK, "test", allow_test=True)
    rows = subset_rows(data.windows, SUBSET)
    labels = data.arrays["labels"][rows]
    both = rows[[(l == 1).any() and (l == 0).any() for l in labels]]
    picks = np.sort(np.random.default_rng(0).choice(both, N, replace=False))
    preds, feats = {}, {}
    for m, _ in METHODS:
        src = FeatureSource(data, m, SUBSET)
        predict = linear_predictor(m, load_linear_heads(TASK, SUBSET, m), src)
        preds[m] = predict(picks)[0].argmax(1).cpu().numpy()                 # seed 0
        feats[m] = src(picks).float().cpu()
    ref = torch.cat([feats[m][i].flatten(1).T for m in ("bilinear", "ours_A") for i in range(N)])
    mean = ref.mean(0)
    basis = torch.linalg.svd(ref[::7] - mean, full_matrices=False).Vh[:3].T
    proj = (ref - mean) @ basis
    lo, hi = proj.quantile(0.01, 0), proj.quantile(0.99, 0)
    cols = ["RGB guidance", "Label"] + [f"{name} prediction" for _, name in METHODS] + ["Bilinear features (PCA)", "Our features (PCA)"]
    fig, axes = plt.subplots(N, len(cols), figsize=(2.0 * len(cols), 2.1 * N), facecolor="#fcfcfb")
    for i, r in enumerate(picks):
        panels = [data.arrays["rgb"][r].transpose(1, 2, 0), label_rgb(data.arrays["labels"][r])]
        panels += [label_rgb(np.where(data.arrays["labels"][r] < 0, -1, preds[m][i])) for m, _ in METHODS]
        panels += [pca_rgb(feats[m][i], basis, mean, lo, hi) for m in ("bilinear", "ours_A")]
        for j, img in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(img, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(cols[j], fontsize=8, color="#0b0b0b")
    fig.text(0.01, 0.005, "Sen1Floods11 test, S1+S2 input, 224x224 windows chosen at random (seed 0) among windows "
             "with water and land. Water: blue; land: light grey; unlabelled: white.", fontsize=7, color="#52514e")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "fig_qualitative_sen1floods11.png", dpi=150, facecolor="#fcfcfb")
    print("windows:", picks.tolist())


if __name__ == "__main__":
    main()
