"""Task metrics from per-chip counts (research plan, Shared setup: Metrics).

A scorer turns one chip's prediction into a flat vector of additive counts. Summing the
vectors of any set of chips and calling ``metrics`` gives the dataset-level metrics
(PANGAEA accumulates a global confusion matrix the same way). The paired bootstrap
(``eoup.eval.bootstrap``) resamples these per-chip vectors.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _neighbour_differs(labels: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Boundary pixels: a valid pixel with a valid 4-neighbour of a different label."""
    out = torch.zeros_like(valid)
    for dim in (0, 1):
        a = labels.narrow(dim, 0, labels.shape[dim] - 1)
        b = labels.narrow(dim, 1, labels.shape[dim] - 1)
        both = valid.narrow(dim, 0, valid.shape[dim] - 1) & valid.narrow(dim, 1, valid.shape[dim] - 1)
        diff = (a != b) & both
        out.narrow(dim, 0, out.shape[dim] - 1).logical_or_(diff)
        out.narrow(dim, 1, out.shape[dim] - 1).logical_or_(diff)
    return out


def _dilate(mask: torch.Tensor, radius: int) -> torch.Tensor:
    k = 2 * radius + 1
    return F.max_pool2d(mask[None, None].float(), k, stride=1, padding=radius)[0, 0] > 0


class SegScorer:
    """Confusion matrix and boundary-F1 counts for one segmentation task.

    Count vector layout: ``C*C`` confusion entries (row = true, column = predicted), then for
    each tolerance ``[pred_boundary, pred_matched, true_boundary, true_matched]``.
    """

    def __init__(self, num_classes: int, ignore_index: int, main_class: int | None = None,
                 tolerances: tuple[int, ...] = (1, 2)):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.main_class = main_class
        self.tolerances = tolerances
        self.size = num_classes * num_classes + 4 * len(tolerances)

    def counts(self, pred: torch.Tensor, target: torch.Tensor) -> np.ndarray:
        """Counts for one chip. ``pred`` and ``target`` are (H, W) integer maps."""
        c = self.num_classes
        valid = target != self.ignore_index
        t, p = target[valid].long(), pred[valid].long()
        cm = torch.bincount(t * c + p, minlength=c * c).reshape(c, c)
        bnd = []
        true_b = _neighbour_differs(target, valid)
        pred_b = _neighbour_differs(torch.where(valid, pred, -1), valid)
        for r in self.tolerances:
            pred_matched = pred_b & _dilate(true_b, r)
            true_matched = true_b & _dilate(pred_b, r)
            bnd += [pred_b.sum(), pred_matched.sum(), true_b.sum(), true_matched.sum()]
        return np.concatenate([cm.flatten().cpu().numpy(), torch.stack(bnd).cpu().numpy()]).astype(np.float64)

    def metrics(self, counts: np.ndarray) -> dict[str, float]:
        """Dataset-level metrics from summed counts."""
        c = self.num_classes
        cm = counts[: c * c].reshape(c, c)
        tp = np.diag(cm)
        true_n, pred_n = cm.sum(1), cm.sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            iou = tp / (true_n + pred_n - tp)
            prec = tp / pred_n
            rec = tp / true_n
            # Dice form: 0 for a class that is labelled but never predicted (or the reverse),
            # NaN only when the class is absent from both, exactly like IoU; F1 = 2 IoU / (1 + IoU).
            f1 = 2 * tp / (true_n + pred_n)
        out = {"mIoU": float(np.nanmean(iou) * 100), "mF1": float(np.nanmean(f1) * 100),
               "accuracy": float(tp.sum() / cm.sum() * 100)}
        for k in range(c):
            out |= {f"IoU_{k}": iou[k] * 100, f"precision_{k}": prec[k] * 100,
                    f"recall_{k}": rec[k] * 100, f"F1_{k}": f1[k] * 100}
        if self.main_class is not None:
            out["IoU_main"] = iou[self.main_class] * 100
            out["F1_main"] = f1[self.main_class] * 100
        b = counts[c * c:].reshape(len(self.tolerances), 4)
        for r, (pb, pm, tb, tm) in zip(self.tolerances, b):
            p_, r_ = (pm / pb if pb else np.nan), (tm / tb if tb else np.nan)
            out[f"boundary_precision_{r}px"] = p_ * 100
            out[f"boundary_recall_{r}px"] = r_ * 100
            out[f"boundary_F1_{r}px"] = 2 * p_ * r_ / (p_ + r_) * 100 if p_ + r_ else 0.0
        return {k: float(v) for k, v in out.items()}

    def column_names(self) -> list[str]:
        c = self.num_classes
        names = [f"cm_{i}_{j}" for i in range(c) for j in range(c)]
        for r in self.tolerances:
            names += [f"bnd{r}_pred", f"bnd{r}_pred_matched", f"bnd{r}_true", f"bnd{r}_true_matched"]
        return names


class RegScorer:
    """Squared, absolute and signed error sums, overall and per target-quantile bin.

    Count vector layout: ``[n, sse, sae, se]`` then ``[n, sse, sae, se]`` per bin. Bin edges
    are fixed from the validation targets (``quantile_edges``) so they are the same for every
    method being compared.
    """

    def __init__(self, bin_edges: np.ndarray):
        self.bin_edges = np.asarray(bin_edges, dtype=np.float64)
        self.n_bins = len(self.bin_edges) + 1
        self.size = 4 * (1 + self.n_bins)

    @staticmethod
    def quantile_edges(targets: np.ndarray, n_bins: int = 5) -> np.ndarray:
        return np.quantile(targets, np.linspace(0, 1, n_bins + 1)[1:-1])

    def counts(self, pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor | None = None) -> np.ndarray:
        if valid is None:
            valid = torch.ones_like(target, dtype=torch.bool)
        p, t = pred[valid].double(), target[valid].double()
        err = p - t
        bins = torch.bucketize(t, torch.as_tensor(self.bin_edges, device=t.device, dtype=t.dtype))
        rows = [torch.stack([torch.tensor(float(err.numel()), device=t.device, dtype=t.dtype),
                             (err ** 2).sum(), err.abs().sum(), err.sum()])]
        for k in range(self.n_bins):
            e = err[bins == k]
            rows.append(torch.stack([torch.tensor(float(e.numel()), device=t.device, dtype=t.dtype),
                                     (e ** 2).sum(), e.abs().sum(), e.sum()]))
        return torch.cat(rows).cpu().numpy()

    def metrics(self, counts: np.ndarray) -> dict[str, float]:
        rows = counts.reshape(1 + self.n_bins, 4)
        out = {}
        for name, (n, sse, sae, se) in zip(["all"] + [f"q{k}" for k in range(self.n_bins)], rows):
            n = max(n, 1.0)
            suffix = "" if name == "all" else f"_{name}"
            out[f"RMSE{suffix}"] = float(np.sqrt(sse / n))
            out[f"MAE{suffix}"] = float(sae / n)
            out[f"bias{suffix}"] = float(se / n)
        return out

    def column_names(self) -> list[str]:
        return [f"{g}_{s}" for g in ["all"] + [f"q{k}" for k in range(self.n_bins)]
                for s in ("n", "sse", "sae", "se")]
