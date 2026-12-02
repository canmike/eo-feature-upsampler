"""Compare ``evaluate_test.py --split val --dry-run`` output with the recorded validation scores.

Reads lines ``val <task> <subset> <method> <metric>=<value>`` from a log and checks each against the
3-seed mean of the recorded validation metric (``results/metrics``). Exit code 1 if any differs by more
than ``--tol`` or has no record; used to gate a changed code path before test scoring (D56).

    python scripts/check_dry_run.py logs/ua_check.txt --tol 0.02
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from eoup.encoders.terramind import RUN_SUFFIX
from eoup.eval.records import load_metrics

LINE = re.compile(r"^val (\S+)\s+(\S+)\s+(\S+)\s+(\w+)=([-\d.]+)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path)
    p.add_argument("--tol", type=float, default=0.02)
    args = p.parse_args()
    m = load_metrics()
    m = m[(m.split == "val") & m.run_id.str.endswith(tuple(f"_s{s}{RUN_SUFFIX}" for s in range(3)))]
    ok, n = True, 0
    for line in args.log.read_text().splitlines():
        hit = LINE.match(line)
        if not hit:
            continue
        task, subset, method, metric, value = hit.groups()
        rec = m[(m.task == task) & (m.modality_subset == subset) & (m.method == method) & (m.metric == metric)]
        want = rec.value.mean() if len(rec) else float("nan")
        diff = abs(float(value) - want)
        good = diff <= args.tol
        ok &= good
        n += 1
        print(f"{task} {subset} {method} {metric}: dry run {float(value):.3f}, recorded {want:.3f} "
              f"({len(rec)} seeds) -> {'OK' if good else 'MISMATCH'}", flush=True)
    sys.exit(0 if ok and n else 1)


if __name__ == "__main__":
    main()
