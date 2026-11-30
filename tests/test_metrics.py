import numpy as np
import pytest
import torch
from sklearn.metrics import confusion_matrix, jaccard_score, precision_recall_fscore_support

from eoup.eval.metrics import RegScorer, SegScorer


def _random_maps(c: int, seed: int = 0, size: int = 64):
    g = torch.Generator().manual_seed(seed)
    target = torch.randint(0, c, (size, size), generator=g)
    target[:5] = -1  # ignored rows
    pred = torch.where(torch.rand(size, size, generator=g) < 0.7, target.clamp(min=0),
                       torch.randint(0, c, (size, size), generator=g))
    return pred, target


@pytest.mark.parametrize("c", [2, 5])
def test_seg_metrics_match_sklearn(c):
    scorer = SegScorer(num_classes=c, ignore_index=-1, main_class=1)
    chips = [_random_maps(c, seed) for seed in range(3)]
    total = sum(scorer.counts(p, t) for p, t in chips)
    m = scorer.metrics(total)

    t_all = np.concatenate([t[t != -1].numpy() for _, t in chips])
    p_all = np.concatenate([p[t != -1].numpy() for p, t in chips])
    np.testing.assert_array_equal(total[: c * c].reshape(c, c), confusion_matrix(t_all, p_all, labels=range(c)))
    assert m["mIoU"] == pytest.approx(100 * jaccard_score(t_all, p_all, average="macro"))
    prec, rec, f1, _ = precision_recall_fscore_support(t_all, p_all, labels=range(c), zero_division=0)
    for k in range(c):
        assert m[f"precision_{k}"] == pytest.approx(100 * prec[k])
        assert m[f"recall_{k}"] == pytest.approx(100 * rec[k])
        assert m[f"F1_{k}"] == pytest.approx(100 * f1[k])
    assert m["IoU_main"] == pytest.approx(m["IoU_1"])
    assert m["mF1"] == pytest.approx(100 * f1.mean())
    assert m["F1_main"] == pytest.approx(m["F1_1"])


def test_f1_of_a_class_never_predicted_is_zero():
    """A labelled class that is never predicted counts as F1 = 0 in mF1 (as IoU = 0 in mIoU);
    a class absent from labels and predictions is left out of both."""
    scorer = SegScorer(num_classes=3, ignore_index=-1)
    target = torch.tensor([[0, 0, 1, 1]])
    pred = torch.tensor([[0, 0, 0, 0]])                  # class 1 never predicted, class 2 absent
    m = scorer.metrics(scorer.counts(pred, target))
    assert m["F1_1"] == 0.0 and np.isnan(m["F1_2"])
    f1_0 = 2 * 2 / (2 + 4)
    assert m["mF1"] == pytest.approx(100 * (f1_0 + 0.0) / 2)
    for k in (0, 1):                                      # Dice identity, per class
        iou = m[f"IoU_{k}"] / 100
        assert m[f"F1_{k}"] / 100 == pytest.approx(2 * iou / (1 + iou))


def test_boundary_f1_perfect_and_shifted():
    scorer = SegScorer(num_classes=2, ignore_index=-1, tolerances=(1, 2))
    target = torch.zeros(32, 32, dtype=torch.long)
    target[:, 16:] = 1
    assert scorer.metrics(scorer.counts(target, target))["boundary_F1_1px"] == pytest.approx(100)
    shifted = torch.zeros_like(target)
    shifted[:, 18:] = 1  # edge moved by 2 px: matched at 2 px tolerance, not at 1 px
    m = scorer.metrics(scorer.counts(shifted, target))
    assert m["boundary_F1_2px"] == pytest.approx(100)
    assert m["boundary_F1_1px"] < 100


def test_boundary_ignores_ignore_pixels():
    scorer = SegScorer(num_classes=2, ignore_index=-1)
    target = torch.zeros(16, 16, dtype=torch.long)
    target[:, 8:] = -1  # an edge to the ignore region is not a boundary
    counts = scorer.counts(torch.zeros_like(target), target)
    assert counts[4:].sum() == 0


def test_regression_metrics():
    edges = np.array([1.0, 2.0])
    scorer = RegScorer(edges)
    target = torch.tensor([[0.5, 1.5], [2.5, 3.5]])
    pred = target + torch.tensor([[1.0, -1.0], [2.0, 0.0]])
    m = scorer.metrics(scorer.counts(pred, target))
    assert m["RMSE"] == pytest.approx(np.sqrt((1 + 1 + 4 + 0) / 4))
    assert m["MAE"] == pytest.approx(1.0)
    assert m["bias"] == pytest.approx(0.5)
    assert m["RMSE_q0"] == pytest.approx(1.0) and m["RMSE_q2"] == pytest.approx(np.sqrt(2.0))
