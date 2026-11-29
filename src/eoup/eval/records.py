"""Run records required by the research plan (Repository and records).

Every run writes three files, one per run so parallel runs never share a file:
  results/runs/<run_id>.json      config, git commit, seed, checksums, times, GPU, memory
  results/metrics/<run_id>.csv    long format: run_id, step, method, encoder, task, split,
                                  modality_subset, seed, metric, value
  results/per_chip/<run_id>.csv   one row per chip with the additive counts (for the bootstrap)
``load_metrics()`` concatenates all metric files.
"""

from __future__ import annotations

import hashlib
import json
import platform
import socket
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from eoup.paths import PROJECT_ROOT, RESULTS_ROOT

METRIC_COLUMNS = ["run_id", "step", "method", "encoder", "task", "split", "modality_subset",
                  "seed", "metric", "value"]


def git_state() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class RunRecord:
    """Collects metadata for one run and writes all of its result files."""

    run_id: str
    step: str
    method: str
    encoder: str
    config: dict[str, Any]
    seed: int | None = None
    checksums: dict[str, str] = field(default_factory=dict)
    _start: float = field(default_factory=time.time)
    _git: dict[str, Any] = field(default_factory=git_state)        # at start: the code that ran
    _metric_rows: list[dict[str, Any]] = field(default_factory=list)

    def add_metrics(self, task: str, split: str, subset: str, metrics: dict[str, float]) -> None:
        for name, value in metrics.items():
            self._metric_rows.append({
                "run_id": self.run_id, "step": self.step, "method": self.method,
                "encoder": self.encoder, "task": task, "split": split, "modality_subset": subset,
                "seed": self.seed, "metric": name, "value": value,
            })

    def write_per_chip(self, chip_ids: list[str], counts: np.ndarray, columns: list[str],
                       suffix: str = "") -> Path:
        path = RESULTS_ROOT / "per_chip" / f"{self.run_id}{suffix}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(counts, columns=columns)
        df.insert(0, "chip_id", chip_ids)
        df.to_csv(path, index=False)
        return path

    def finish(self) -> None:
        """Write the metrics CSV and the run JSON. Call once at the end of the run."""
        RESULTS_ROOT.joinpath("metrics").mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self._metric_rows, columns=METRIC_COLUMNS).to_csv(
            RESULTS_ROOT / "metrics" / f"{self.run_id}.csv", index=False)
        gpu = None
        if torch.cuda.is_available():
            gpu = {"name": torch.cuda.get_device_name(0), "count": torch.cuda.device_count(),
                   "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9}
        record = {
            "run_id": self.run_id, "step": self.step, "method": self.method, "encoder": self.encoder,
            "seed": self.seed, "config": self.config, "git": self._git, "checksums": self.checksums,
            "start": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(self._start)),
            "end": time.strftime("%Y-%m-%dT%H:%M:%S"), "wall_seconds": time.time() - self._start,
            "host": socket.gethostname(), "python": platform.python_version(), "torch": torch.__version__,
            "gpu": gpu,
        }
        path = RESULTS_ROOT / "runs" / f"{self.run_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2, default=str))


def load_metrics(step: str | None = None, encoder: str | None = None) -> pd.DataFrame:
    """All metric rows; optionally one step and one encoder (e.g. ``terramind_base``)."""
    files = sorted((RESULTS_ROOT / "metrics").glob("*.csv"))
    df = pd.concat([pd.read_csv(f, dtype={"step": str}) for f in files], ignore_index=True) if files else pd.DataFrame(columns=METRIC_COLUMNS)
    if step is not None:
        df = df[df["step"] == step]
    return df if encoder is None else df[df["encoder"] == encoder]
