"""Billed GPU-hours spent by this project's jobs, from sacct.

dc-hwai allocates whole 4-GPU nodes, so billed GPU-hours = node-hours x 4, whatever the
job used. Jobs are attributed to this project by their log path or name prefix "eoup".

    python scripts/compute_spend.py [--since 2026-11-23] [--cap 15]
"""

from __future__ import annotations

import argparse
import subprocess

GPUS_PER_NODE = 4


def sacct_rows(since: str) -> list[dict[str, str]]:
    """Return allocation-level sacct rows for the current user since a date."""
    fields = ["JobID", "JobName", "State", "ElapsedRaw", "NNodes", "Start", "Partition"]
    out = subprocess.run(
        ["sacct", "-X", "-n", "-P", "-S", since, "-o", ",".join(fields)],
        capture_output=True, text=True, check=True,
    ).stdout
    return [dict(zip(fields, line.split("|"))) for line in out.strip().splitlines() if line]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--since", default="2026-11-23")
    parser.add_argument("--cap", type=float, default=15.0, help="GPU-hour cap to report against")
    args = parser.parse_args()

    total = 0.0
    print(f"{'JobID':<14}{'Name':<28}{'State':<12}{'Elapsed':>10}{'GPU-h':>8}")
    for r in sacct_rows(args.since):
        if not r["JobName"].startswith("eoup"):
            continue
        gpu_h = int(r["ElapsedRaw"] or 0) / 3600 * int(r["NNodes"] or 0) * GPUS_PER_NODE
        total += gpu_h
        print(f"{r['JobID']:<14}{r['JobName'][:27]:<28}{r['State'][:11]:<12}"
              f"{int(r['ElapsedRaw'] or 0) / 60:>9.1f}m{gpu_h:>8.2f}")
    print(f"\nTotal billed: {total:.2f} GPU-h of {args.cap:.1f} cap ({100 * total / args.cap:.0f}%)")


if __name__ == "__main__":
    main()
