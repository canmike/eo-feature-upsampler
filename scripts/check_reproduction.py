"""Gate for the expensive Part 1 phase: did the step 1.1 reproduction check pass? (D4)

Compares TerraMind-B + UPerNet validation mIoU (results/metrics/step_1_1_*.csv) with the
published TerraMind-B numbers (TerraMesh paper, Table 3; test split).
Exit code 0: every available dataset is no more than TOLERANCE below its reference;
1: at least one is more than TOLERANCE below (likely a pipeline bug); 2: no results yet.
AI4SmallFarms is reported but not gated (D19 changes its training objective).
"""

from __future__ import annotations

import sys

import pandas as pd

from eoup.paths import RESULTS_ROOT

REFERENCE = {"hlsburnscars": 82.42, "mados": 69.52, "sen1floods11": 90.62, "ai4smallfarms": 28.12}
GATED = ("hlsburnscars", "mados", "sen1floods11")
TOLERANCE = 3.0


def main() -> int:
    files = sorted((RESULTS_ROOT / "metrics").glob("step_1_1_terramind_base_*.csv"))
    if not files:
        print("step 1.1: no results yet")
        return 2
    df = pd.concat(pd.read_csv(f) for f in files)
    df = df[df.metric == "mIoU"]
    failed = False
    for task, ref in REFERENCE.items():
        row = df[df.task == task]
        if row.empty:
            print(f"{task:14s} reference {ref:6.2f}  ours   n/a")
            continue
        ours = float(row.value.iloc[0])
        bad = task in GATED and ours < ref - TOLERANCE
        failed |= bad
        print(f"{task:14s} reference {ref:6.2f}  ours {ours:6.2f}  diff {ours - ref:+6.2f}  {'FAIL' if bad else 'ok'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
