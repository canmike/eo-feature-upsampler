"""Gate G0 tables from the Part 1 results (validation only).

Writes results/g0/*.csv and results/g0/summary.md:
  scores.csv     per task, subset and method: seed mean and std of the main metrics
  gains.csv      paired bootstrap (chips, 1,000 resamples, 3 seeds) of every method vs bilinear:
                 mIoU (RMSE), main-class IoU and boundary F1 at 1 and 2 px (D29)
  controls.csv   E0 vs its random-guidance control
  best_baseline.csv  G0 item 6: best of E0, NAF, Upsample Anything, filters, raw-band concat

    python scripts/g0_summary.py
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from eoup.data.tasks import TASKS
from eoup.eval.bootstrap import paired_bootstrap
from eoup.eval.metrics import RegScorer, SegScorer
from eoup.eval.records import load_metrics
from eoup.paths import RESULTS_ROOT

OUT = RESULTS_ROOT / "g0"
HEAD_METHODS = ["bilinear", "bilinear_full", "anyup_paper", "anyup_multi", "anyup_paper_ctrl", "anyup_multi_ctrl",
                "naf", "ua", "guided_filter", "jbu", "rawcat_linear", "rawcat_conv", "reachability_anyup"]
BASELINES_G0 = ["anyup_paper", "anyup_multi", "naf", "ua", "guided_filter", "jbu", "rawcat_linear"]
BOUNDARY = ["boundary_F1_1px", "boundary_F1_2px"]
# Boundary F1 is not reported where the validation labels have almost no class boundaries (D29).
NO_BOUNDARY = {"mados"}
RUN_RE = re.compile(r"step_(?P<step>[\d_]+?)_(?P<method>[a-z_]+?)_(?P<task>[a-z0-9]+)_(?P<subset>S1S2|S1|S2)_s(?P<seed>\d+)$")


def scorer_for(task: str):
    spec = TASKS[task]
    if spec.kind == "segmentation":
        return SegScorer(spec.num_classes, spec.ignore_index, spec.main_class), "mIoU", 1
    return RegScorer(np.zeros(4)), "RMSE", -1


def per_chip_counts(task: str, subset_key: str, method: str) -> tuple[list[str], np.ndarray] | None:
    files = sorted((RESULTS_ROOT / "per_chip").glob(f"step_*_{method}_{task}_{subset_key}_s*.csv"))
    files = [f for f in files if (m := RUN_RE.match(f.stem)) and m["method"] == method]
    if not files:
        return None
    frames = [pd.read_csv(f) for f in files]
    ids = frames[0].chip_id.tolist()
    assert all(f.chip_id.tolist() == ids for f in frames), f"chip order differs for {method}"
    return ids, np.stack([f.drop(columns="chip_id").to_numpy(np.float64) for f in frames])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    m = load_metrics()
    heads = m[m.method.isin(HEAD_METHODS) & (m.split == "val")]
    keep = ["mIoU", "IoU_main", "boundary_F1_1px", "boundary_F1_2px", "RMSE", "MAE", "bias"]
    scores = (heads[heads.metric.isin(keep)]
              .groupby(["task", "modality_subset", "method", "metric"]).value.agg(["mean", "std", "count"]).reset_index())
    scores.to_csv(OUT / "scores.csv", index=False)

    gains, controls = [], []
    for (task, subset), _ in heads.groupby(["task", "modality_subset"]):
        key = subset.replace("+", "")
        scorer, metric, sign = scorer_for(task)
        base = per_chip_counts(task, key, "bilinear")
        if base is None:
            continue
        for method in HEAD_METHODS:
            if method == "bilinear" or (cur := per_chip_counts(task, key, method)) is None:
                continue
            if cur[0] != base[0]:
                print(f"skip {task} {subset} {method}: chips differ from bilinear")
                continue
            names = [metric] + (["IoU_main"] if TASKS[task].main_class is not None else [])
            if TASKS[task].kind == "segmentation" and task not in NO_BOUNDARY:
                names += BOUNDARY
            for name in names:
                g = paired_bootstrap(cur[1], base[1], scorer.metrics, name)
                better = g.significant_positive if sign > 0 or name != metric else g.significant_negative
                gains.append({"task": task, "subset": subset, "method": method, "metric": name,
                              "score": g.score_a, "bilinear": g.score_b, "gain": g.mean, "lo": g.lo, "hi": g.hi,
                              "beats_bilinear": better})
        for e0 in ("anyup_paper", "anyup_multi"):
            a, c = per_chip_counts(task, key, e0), per_chip_counts(task, key, f"{e0}_ctrl")
            if a and c and a[0] == c[0]:
                g = paired_bootstrap(a[1], c[1], scorer.metrics, metric)
                controls.append({"task": task, "subset": subset, "method": e0, "metric": metric, "correct_guidance": g.score_a,
                                 "random_guidance": g.score_b, "gain": g.mean, "lo": g.lo, "hi": g.hi})
    gains = pd.DataFrame(gains)
    gains.to_csv(OUT / "gains.csv", index=False)
    pd.DataFrame(controls).to_csv(OUT / "controls.csv", index=False)

    best = []
    main_scores = scores[scores.metric.isin(["mIoU", "RMSE"])]
    for (task, subset), g in main_scores[main_scores.method.isin(BASELINES_G0)].groupby(["task", "modality_subset"]):
        _, metric, sign = scorer_for(task)
        row = g.loc[(sign * g["mean"]).idxmax()]
        entry = {"task": task, "subset": subset, "metric": metric, "best_method": row.method, "score": row["mean"]}
        if TASKS[task].kind == "segmentation" and task not in NO_BOUNDARY:
            bnd = scores[(scores.task == task) & (scores.modality_subset == subset)
                         & scores.method.isin(BASELINES_G0) & (scores.metric == "boundary_F1_1px")].set_index("method")["mean"]
            entry |= {"boundary_F1_1px": bnd.get(row.method), "best_boundary_method": bnd.idxmax(),
                      "best_boundary_F1_1px": bnd.max()}
        best.append(entry)
    pd.DataFrame(best).to_csv(OUT / "best_baseline.csv", index=False)

    with open(OUT / "summary.md", "w") as f:
        f.write("# G0 tables (validation)\n\n")
        piv = main_scores.pivot_table(index=["task", "modality_subset"], columns="method", values="mean").round(2)
        f.write("## Main metric (mIoU, or RMSE for BioMassters), seed mean\n\n" + piv.to_markdown() + "\n\n")
        bnd = scores[(scores.metric == "boundary_F1_1px") & ~scores.task.isin(NO_BOUNDARY)]
        f.write("## Boundary F1 at 1 px, seed mean (MADOS not reported, D29)\n\n"
                + bnd.pivot_table(index=["task", "modality_subset"], columns="method", values="mean").round(2).to_markdown()
                + "\n\n")
        if len(gains):
            f.write("## Gain over bilinear, 95% bootstrap interval\n\n")
            f.write(gains.round(2).to_markdown(index=False) + "\n\n")
        f.write("## E0 random-guidance control\n\n" + pd.DataFrame(controls).round(2).to_markdown(index=False) + "\n\n")
        f.write("## G0 item 6: best baseline\n\n" + pd.DataFrame(best).round(2).to_markdown(index=False) + "\n")
    print((OUT / "summary.md").read_text())


if __name__ == "__main__":
    main()
