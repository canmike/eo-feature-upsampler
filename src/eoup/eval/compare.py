"""Paired comparisons of two methods on the same validation chips, from per-chip counts.

Run ids follow ``step_<step>_<method>_<task>_<subset>_s<seed>[_<encoder>]`` (``eoup.eval.records``);
only runs of the current encoder (``EOUP_ENCODER``) are compared.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from eoup.data.cache import subset_key
from eoup.data.tasks import TASKS
from eoup.encoders.terramind import RUN_SUFFIX
from eoup.eval.bootstrap import paired_bootstrap
from eoup.eval.metrics import RegScorer, SegScorer
from eoup.paths import RESULTS_ROOT

NO_BOUNDARY = {"mados"}          # D29: too few labelled class boundaries


def per_chip(method: str, task: str, subset: str, step: str | None = None) -> tuple[list[str], np.ndarray] | None:
    """Chip ids and counts (seeds, chips, K) of one method, task and subset; None if absent."""
    key = subset_key(subset)
    step_re = r"[\d_]+" if step is None else re.escape(step.replace(".", "_"))
    pattern = re.compile(rf"^step_{step_re}_{re.escape(method)}_{task}_{key}_s\d+{RUN_SUFFIX}$")
    files = sorted(f for f in (RESULTS_ROOT / "per_chip").glob(f"step_*_{task}_{key}_s*.csv") if pattern.match(f.stem))
    if not files:
        return None
    frames = [pd.read_csv(f) for f in files]
    ids = frames[0].chip_id.tolist()
    assert all(f.chip_id.tolist() == ids for f in frames), f"chip order differs across seeds: {method}"
    return ids, np.stack([f.drop(columns="chip_id").to_numpy(np.float64) for f in frames])


def metric_names(task: str) -> list[str]:
    spec = TASKS[task]
    if spec.kind != "segmentation":
        return ["RMSE"]
    names = ["mIoU"] + (["IoU_main"] if spec.main_class is not None else [])
    return names + ([] if task in NO_BOUNDARY else ["boundary_F1_1px"])


def scorer(task: str):
    spec = TASKS[task]
    if spec.kind == "segmentation":
        return SegScorer(spec.num_classes, spec.ignore_index, spec.main_class)
    return RegScorer(np.zeros(4))


def compare(task: str, subset: str, a: str, b: str, step_a: str | None = None, step_b: str | None = None,
            n_boot: int = 1000) -> list[dict]:
    """Gain of method ``a`` over ``b`` (a - b) with 95% intervals, per metric."""
    ca, cb = per_chip(a, task, subset, step_a), per_chip(b, task, subset, step_b)
    if ca is None or cb is None:
        return []
    assert ca[0] == cb[0], f"{a} and {b} were scored on different chips"
    sc = scorer(task)
    rows = []
    for name in metric_names(task):
        g = paired_bootstrap(ca[1], cb[1], sc.metrics, name, n_boot=n_boot)
        better = g.significant_negative if name == "RMSE" else g.significant_positive
        rows.append({"task": task, "subset": subset, "method": a, "vs": b, "metric": name, "score": g.score_a,
                     "score_vs": g.score_b, "gain": g.mean, "lo": g.lo, "hi": g.hi, "better": better})
    return rows
