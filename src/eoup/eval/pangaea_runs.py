"""Where PANGAEA decoder runs live (``scripts/run_pangaea.py`` trains them, ``scripts/score_decoders.py``
scores them with our scorer)."""

from __future__ import annotations

from pathlib import Path

from eoup.paths import CHECKPOINT_ROOT


def run_name(step: str, encoder: str, decoder: str, task: str, subset: str, seed: int) -> str:
    return f"step_{step.replace('.', '_')}_{encoder}_{decoder}_{task}_{subset.replace('+', '')}_s{seed}"


def run_dir(step: str, encoder: str, decoder: str, task: str, subset: str, seed: int) -> Path:
    return CHECKPOINT_ROOT / "pangaea" / run_name(step, encoder, decoder, task, subset, seed)


def best_experiment(directory: Path) -> Path:
    """The newest experiment directory holding a best checkpoint. A run directory can also hold
    earlier failed or killed attempts; experiment names start with a timestamp."""
    return sorted(d for d in directory.iterdir() if any(d.glob("*_best.pth")))[-1]
