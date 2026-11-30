"""Part 2b packages A and B, validation tables (TerraMind-tiny), for the A+B gate report.

  gains.csv        every method vs bilinear; our frozen run A vs each trained literature
                   upsampler (step 2.7) and vs raw-band concatenation (linear); per task and
                   subset, main metric and boundary F1 (paired bootstrap, 3 seeds, 95% intervals)
  min_gain.csv     GEO-Bench tasks, G0 rule (D30): minimum gain = 10% of the step 1.7 gap
                   (100 - patch-perfect ceiling; Sen1Floods11 12.2 -> 1.2), primary if gap >= 3 mIoU

    python scripts/g2b_ab_summary.py      # -> results/g2b_ab/

Steps are explicit: test-split records share method names (step 2.9/2.10) and must not mix in.
"""

from __future__ import annotations

import pandas as pd

from eoup.data.tasks import TASKS
from eoup.eval.compare import compare
from eoup.eval.records import load_metrics
from eoup.paths import RESULTS_ROOT

OUT = RESULTS_ROOT / "g2b_ab"
GEOBENCH = ("cashew", "sacrop")
STEP = {"bilinear": "1.4", "guided_filter": "1.11", "jbu": "1.11", "rawcat_linear": "1.12", "rawcat_conv": "1.12",
        "anyup_paper": "1.10", "anyup_multi": "1.10", "naf": "1.13", "ua": "1.13",
        "jafar": "2.7", "featup": "2.7", "uplift": "2.7"}
TRAINED = ("jafar", "featup", "uplift")


def step_of(task: str, method: str) -> str:
    if method == "ours_A":
        return "2b" if task in GEOBENCH else "2.5"
    return STEP[method]


def row(task, subset, a, b, kind) -> list[dict]:
    return [{**r, "comparison": kind} for r in compare(task, subset, a, b, step_a=step_of(task, a), step_b=step_of(task, b))]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for task, spec in TASKS.items():
        for subset in spec.subsets:
            for m in [*STEP, "ours_A"]:
                if m != "bilinear":
                    rows += row(task, subset, m, "bilinear", "vs_bilinear")
            for m in (*TRAINED, "rawcat_linear"):
                rows += row(task, subset, "ours_A", m, f"ours_A_vs_{m}")
    gains = pd.DataFrame(rows)
    gains.to_csv(OUT / "gains.csv", index=False)

    ceil = pd.read_csv(RESULTS_ROOT / "step_1_7_summary.csv").set_index("task")
    val = load_metrics(step="1.4")
    val = val[val.encoder == "terramind_tiny"]
    out = []
    for task in GEOBENCH:
        bil = val[(val.task == task) & (val.metric == "mIoU") & (val.split == "val")].value.mean()
        gap = ceil.loc[task, "mIoU_gap"]
        out.append({"task": task, "ceiling_mIoU": ceil.loc[task, "mIoU_ceiling"], "bilinear_mIoU": bil,
                    "gap": gap, "min_gain": 0.1 * gap, "primary": gap >= 3})
    pd.DataFrame(out).round(3).to_csv(OUT / "min_gain.csv", index=False)
    print(pd.DataFrame(out).round(2).to_string(index=False))
    print(f"{len(gains)} comparisons -> {OUT}")


if __name__ == "__main__":
    main()
