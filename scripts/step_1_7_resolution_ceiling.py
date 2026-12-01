"""Step 1.7: how much can better upsampling improve each task at most?

For each validation chip and each validation window (D3): reduce the labels to the 16x16
patch grid (class fractions or mean value), upsample bilinearly, merge overlapping windows,
take the argmax (segmentation) and score against the original labels. The distance to a
perfect score is the resolution-limited error. CPU only; labels only.

``--mode nearest`` (Part 2c, E5) copies each perfect patch label to its 16x16 pixels instead:
the best score any prediction without upsampling can reach (in particular its boundary F1).

    python scripts/step_1_7_resolution_ceiling.py [--tasks ...]
    python scripts/step_1_7_resolution_ceiling.py --mode nearest --split test --allow-test --tasks mados
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from eoup.data.tasks import TASKS, TaskData
from eoup.data.windows import WindowMerger, pad_to_window, window_grid
from eoup.eval.ceilings import bilinear, nearest, patch_class_fractions, patch_mean
from eoup.eval.metrics import RegScorer, SegScorer
from eoup.eval.records import RunRecord
from eoup.paths import RESULTS_ROOT


def ceiling_prediction(label: torch.Tensor, spec, windows, mode: str = "bilinear") -> torch.Tensor:
    """Bilinear (or nearest) upsampling of perfect patch-level labels, merged over windows."""
    up = bilinear if mode == "bilinear" else nearest
    h, w = label.shape
    win = spec.window
    if spec.kind == "segmentation":
        merger = WindowMerger(spec.num_classes, h, w)
        for y, x in windows:
            frac = patch_class_fractions(label[y:y + win, x:x + win], spec.num_classes, spec.ignore_index)
            merger.add(up(frac, (win, win)), y, x)
        return merger.result().argmax(0)
    merger = WindowMerger(1, h, w)
    valid = torch.ones_like(label, dtype=torch.bool)
    for y, x in windows:
        m = patch_mean(label[y:y + win, x:x + win], valid[y:y + win, x:x + win])
        merger.add(up(m, (win, win)), y, x)
    return merger.result()[0]


def run_task(task: str, mode: str = "bilinear", split: str = "val", allow_test: bool = False) -> dict[str, float]:
    spec = TASKS[task]
    data = TaskData(task, split, allow_test=allow_test)
    run_id = f"step_1_7_{task}" + ("" if mode == "bilinear" else f"_{mode}") + ("" if split == "val" else f"_{split}")
    record = RunRecord(run_id=run_id, step="1.7", method=f"patch_label_{mode}",
                       encoder="none", config={"task": task, "split": split, "patch": 16, "mode": mode})
    labels = [(c.chip_id, torch.from_numpy(pad_to_window(c.label, spec.ignore_index if spec.kind == "segmentation" else 0,
                                                         spec.window)))
              for c in data]
    if spec.kind == "segmentation":
        scorer = SegScorer(spec.num_classes, spec.ignore_index, spec.main_class)
    else:
        scorer = RegScorer(RegScorer.quantile_edges(np.concatenate([l.numpy().ravel() for _, l in labels])))
    counts = []
    for _, label in labels:
        pred = ceiling_prediction(label, spec, window_grid(*label.shape, "val", spec.window), mode)
        counts.append(scorer.counts(pred, label))
    counts = np.stack(counts)
    metrics = scorer.metrics(counts.sum(0))
    record.add_metrics(task, split, "labels", metrics)
    record.write_per_chip([cid for cid, _ in labels], counts, scorer.column_names())
    record.finish()
    return metrics


def summarize() -> pd.DataFrame:
    """Summary over every task scored so far (rebuilt from the saved metrics)."""
    from eoup.eval.records import load_metrics
    m = load_metrics(step="1.7")
    m = m[(m.method == "patch_label_bilinear") & (m.split == "val")].pivot_table(index="task", columns="metric", values="value")
    rows = []
    for task, r in m.iterrows():
        if TASKS[task].kind == "segmentation":
            rows.append({"task": task, "mIoU_ceiling": r["mIoU"], "mIoU_gap": 100 - r["mIoU"],
                         "main_IoU_ceiling": r.get("IoU_main"), "boundary_F1_1px": r["boundary_F1_1px"],
                         "boundary_F1_2px": r["boundary_F1_2px"]})
        else:
            rows.append({"task": task, "RMSE_ceiling": r["RMSE"], "MAE_ceiling": r["MAE"]})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_ROOT / "step_1_7_summary.csv", index=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", default=list(TASKS))
    parser.add_argument("--mode", default="bilinear", choices=["bilinear", "nearest"])
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--allow-test", action="store_true")
    args = parser.parse_args()
    for task in args.tasks:
        print(task, run_task(task, args.mode, args.split, args.allow_test), flush=True)
    if args.mode == "bilinear" and args.split == "val":
        print(summarize().to_string(index=False))


if __name__ == "__main__":
    main()
