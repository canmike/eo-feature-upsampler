"""Step 1.7: how much can better upsampling improve each task at most?

For each validation chip and each validation window (D3): reduce the labels to the 16x16
patch grid (class fractions or mean value), upsample bilinearly, merge overlapping windows,
take the argmax (segmentation) and score against the original labels. The distance to a
perfect score is the resolution-limited error. CPU only; labels only.

    python scripts/step_1_7_resolution_ceiling.py [--tasks ...]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from eoup.data.tasks import TASKS, TaskData
from eoup.data.windows import WINDOW, WindowMerger, pad_to_window, window_grid
from eoup.eval.ceilings import bilinear, patch_class_fractions, patch_mean
from eoup.eval.metrics import RegScorer, SegScorer
from eoup.eval.records import RunRecord
from eoup.paths import RESULTS_ROOT


def ceiling_prediction(label: torch.Tensor, spec, windows) -> torch.Tensor:
    """Bilinear upsampling of perfect patch-level labels, merged over windows."""
    h, w = label.shape
    if spec.kind == "segmentation":
        merger = WindowMerger(spec.num_classes, h, w)
        for y, x in windows:
            frac = patch_class_fractions(label[y:y + WINDOW, x:x + WINDOW], spec.num_classes, spec.ignore_index)
            merger.add(bilinear(frac, (WINDOW, WINDOW)), y, x)
        return merger.result().argmax(0)
    merger = WindowMerger(1, h, w)
    valid = torch.ones_like(label, dtype=torch.bool)
    for y, x in windows:
        m = patch_mean(label[y:y + WINDOW, x:x + WINDOW], valid[y:y + WINDOW, x:x + WINDOW])
        merger.add(bilinear(m, (WINDOW, WINDOW)), y, x)
    return merger.result()[0]


def run_task(task: str) -> dict[str, float]:
    spec = TASKS[task]
    data = TaskData(task, "val")
    record = RunRecord(run_id=f"step_1_7_{task}", step="1.7", method="patch_label_bilinear",
                       encoder="none", config={"task": task, "split": "val", "patch": 16})
    labels = [(c.chip_id, torch.from_numpy(pad_to_window(c.label, spec.ignore_index if spec.kind == "segmentation" else 0)))
              for c in data]
    if spec.kind == "segmentation":
        scorer = SegScorer(spec.num_classes, spec.ignore_index, spec.main_class)
    else:
        scorer = RegScorer(RegScorer.quantile_edges(np.concatenate([l.numpy().ravel() for _, l in labels])))
    counts = []
    for _, label in labels:
        pred = ceiling_prediction(label, spec, window_grid(*label.shape, "val"))
        counts.append(scorer.counts(pred, label))
    counts = np.stack(counts)
    metrics = scorer.metrics(counts.sum(0))
    record.add_metrics(task, "val", "labels", metrics)
    record.write_per_chip([cid for cid, _ in labels], counts, scorer.column_names())
    record.finish()
    return metrics


def summarize() -> pd.DataFrame:
    """Summary over every task scored so far (rebuilt from the saved metrics)."""
    from eoup.eval.records import load_metrics
    m = load_metrics(step="1.7").pivot_table(index="task", columns="metric", values="value")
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
    args = parser.parse_args()
    for task in args.tasks:
        print(task, run_task(task), flush=True)
    print(summarize().to_string(index=False))


if __name__ == "__main__":
    main()
