"""Run a list of shell commands on the GPUs of one node, one command per GPU at a time.

Commands are taken in file order (put the longest first for good packing). Each runs with
CUDA_VISIBLE_DEVICES set to a free GPU and logs to <log_dir>/<index>.log. Exit code 1 if any
command failed, so the SLURM job state reflects failures.

    python scripts/gpu_queue.py jobs/j1_commands.txt --gpus 4 --log-dir logs/j1_$SLURM_JOB_ID
"""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("commands", type=Path)
    p.add_argument("--gpus", type=int, default=4)
    p.add_argument("--log-dir", type=Path, required=True)
    args = p.parse_args()

    commands = [c.strip() for c in args.commands.read_text().splitlines() if c.strip() and not c.startswith("#")]
    args.log_dir.mkdir(parents=True, exist_ok=True)
    pending = list(enumerate(commands))
    running: dict[int, tuple[int, subprocess.Popen, float]] = {}  # gpu -> (index, process, start)
    failed = []
    while pending or running:
        for gpu in range(args.gpus):
            if gpu not in running and pending:
                idx, cmd = pending.pop(0)
                log = open(args.log_dir / f"{idx:02d}.log", "w")
                env = os.environ | {"CUDA_VISIBLE_DEVICES": str(gpu)}
                proc = subprocess.Popen(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT, env=env)
                running[gpu] = (idx, proc, time.time())
                print(f"[gpu {gpu}] start #{idx}: {cmd}", flush=True)
        for gpu, (idx, proc, start) in list(running.items()):
            if proc.poll() is not None:
                minutes = (time.time() - start) / 60
                status = "ok" if proc.returncode == 0 else f"FAILED ({proc.returncode})"
                print(f"[gpu {gpu}] done  #{idx} in {minutes:.1f} min: {status}", flush=True)
                if proc.returncode:
                    failed.append(idx)
                del running[gpu]
        time.sleep(5)
    print(f"all done; failed: {failed or 'none'}", flush=True)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
