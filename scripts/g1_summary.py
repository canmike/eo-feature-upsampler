"""Gate G1 tables (validation): steps 2.5 and 2.6, and the G1 condition.

Writes results/g1/{gains,selection,g1_condition}.csv and results/g1/summary.md.
  gains          every run vs bilinear, the filters, raw-band concatenation (linear), E0, NAF and
                 Upsample Anything, per task and subset (paired bootstrap, 3 seeds, 95% intervals)
  selection      step 2.5: mean over the primary task-subsets of the gain over bilinear in units of
                 the task's G0 minimum gain (D30); the best run is kept unless an earlier run in the
                 order A, B, C is within its 95% interval. Step 2.6: V3 against the chosen V1 run
                 and against B (same objective and initialization), on the subsets with S2.
  g1_condition   the chosen run vs bilinear and both filters on every primary task and subset

    python scripts/g1_summary.py                        # TerraMind-tiny (G1)
    EOUP_ENCODER=base python scripts/g1_summary.py      # TerraMind-base (Part 2b package C, G1-base):
        runs A, C (step 2.5 order), V3 (step 2.6) and S1-only (vs the chosen run on S1 subsets)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from eoup.data.tasks import TASKS
from eoup.encoders.terramind import ENCODER, RUN_SUFFIX
from eoup.eval.bootstrap import bootstrap_gains
from eoup.eval.compare import compare, per_chip, scorer
from eoup.paths import RESULTS_ROOT

OUT = RESULTS_ROOT / f"g1{RUN_SUFFIX}"
if ENCODER == "tiny":
    RUNS = {"ours_A": "2.5", "ours_B": "2.5", "ours_C": "2.5", "ours_V3": "2.6"}
    ORDER, V3, V3_REFS = ["ours_A", "ours_B", "ours_C"], "ours_V3", ["ours_B"]
else:
    RUNS = {f"ours_{r}{RUN_SUFFIX}": "2b.C" for r in ("A", "C", "V3", "S1")}
    ORDER, V3, V3_REFS = [f"ours_A{RUN_SUFFIX}", f"ours_C{RUN_SUFFIX}"], f"ours_V3{RUN_SUFFIX}", []
BASELINES = ["bilinear", "guided_filter", "jbu", "rawcat_linear", "anyup_paper", "anyup_multi", "naf", "ua"]
MIN_GAIN = {"sen1floods11": 1.2, "mados": 0.7, "biomassters": 5.0}          # G0 (D30)
PRIMARY = [(t, s) for t in MIN_GAIN for s in TASKS[t].subsets]


def main_metric(task: str) -> tuple[str, int]:
    return ("RMSE", -1) if TASKS[task].kind == "regression" else ("mIoU", 1)


def normalized_gains(run: str, pairs: list[tuple[str, str]]) -> np.ndarray | None:
    """(n_boot, len(pairs)) gains over bilinear in units of the minimum gain (positive = better)."""
    cols = []
    for task, subset in pairs:
        a, b = per_chip(run, task, subset, RUNS[run]), per_chip("bilinear", task, subset)
        if a is None or b is None:
            return None
        metric, sign = main_metric(task)
        cols.append(sign * bootstrap_gains(a[1], b[1], scorer(task).metrics, metric) / MIN_GAIN[task])
    return np.stack(cols, 1)


def summarize(samples: np.ndarray) -> dict[str, float]:
    m = samples.mean(1)
    return {"mean": float(m.mean()), "lo": float(np.percentile(m, 2.5)), "hi": float(np.percentile(m, 97.5))}


def select(runs: list[str], pairs: list[tuple[str, str]], step: str) -> tuple[list[dict], str | None]:
    """Rows per run, and the chosen run: the best by mean normalized gain, unless a run earlier
    in ``runs`` (the plan's preference order) is within the best run's 95% interval."""
    samples = {r: s for r in runs if (s := normalized_gains(r, pairs)) is not None}
    if not samples:
        return [], None
    best = max(samples, key=lambda r: samples[r].mean())
    rows = {}
    for r, smp in samples.items():
        diff = smp.mean(1) - samples[best].mean(1)
        rows[r] = {"step": step, "run": r, **summarize(smp), "diff_to_best": float(diff.mean()),
                   "diff_lo": float(np.percentile(diff, 2.5)), "diff_hi": float(np.percentile(diff, 97.5))}
    chosen = next(r for r in samples if r == best or rows[r]["diff_lo"] <= 0 <= rows[r]["diff_hi"])
    return list(rows.values()), chosen


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gains = []
    for task, spec in TASKS.items():
        for subset in spec.subsets:
            for run, step in RUNS.items():
                for base in BASELINES:
                    gains += compare(task, subset, run, base, step_a=step)
    gains = pd.DataFrame(gains)
    gains.to_csv(OUT / "gains.csv", index=False)

    sel_rows, chosen = select(ORDER, PRIMARY, "2.5")                                   # step 2.5 order
    s2_pairs = [(t, s) for t, s in PRIMARY if "S2" in s]
    v3_rows = []
    if chosen:
        for ref in dict.fromkeys([chosen, *V3_REFS]):
            rows, _ = select([V3, ref], s2_pairs, f"2.6 (V3 vs {ref})")                # V3 preferred
            v3_rows += rows
        if ENCODER != "tiny":                     # S1-only run vs the chosen run on the subsets with S1 only
            s1 = f"ours_S1{RUN_SUFFIX}"
            rows, _ = select([s1, chosen], [(t, s) for t, s in PRIMARY if s == "S1"], f"S1-only vs {chosen}")
            v3_rows += rows
    selection = pd.DataFrame(sel_rows + v3_rows)
    selection.to_csv(OUT / "selection.csv", index=False)

    cond = gains[(gains.method == chosen) & gains.vs.isin(["bilinear", "guided_filter", "jbu"])
                 & gains.apply(lambda r: (r.task, r.subset) in PRIMARY and r.metric == main_metric(r.task)[0], axis=1)]
    cond.to_csv(OUT / "g1_condition.csv", index=False)

    def ci(df: pd.DataFrame) -> pd.Series:
        return df.apply(lambda r: f"{r.gain:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]", axis=1)

    with open(OUT / "summary.md", "w") as f:
        f.write("# G1 tables (validation)\n\n## Step 2.5/2.6 selection (mean normalized gain over bilinear)\n\n")
        f.write(selection.round(3).to_markdown(index=False) + f"\n\nChosen run: **{chosen}**\n\n")
        f.write("## G1 condition: chosen run vs bilinear and both filters (primary tasks)\n\n")
        if len(cond):
            f.write(cond.assign(ci=ci(cond))[["task", "subset", "vs", "metric", "score", "score_vs", "ci", "better"]]
                    .round(2).to_markdown(index=False) + "\n\n")
        for metric in ("mIoU", "RMSE", "boundary_F1_1px"):
            g = gains[gains.metric == metric]
            if len(g):
                piv = g.assign(ci=ci(g)).pivot_table(index=["task", "subset", "vs"], columns="method", values="ci",
                                                     aggfunc="first")
                f.write(f"## Gain of each run, {metric}\n\n" + piv.to_markdown() + "\n\n")
    print((OUT / "summary.md").read_text())


if __name__ == "__main__":
    main()
