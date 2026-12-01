"""Repository paths. Everything is relative to the repo root (CLAUDE.md, Storage)."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data"
WEIGHTS_ROOT = PROJECT_ROOT / "weights"
CACHE_ROOT = PROJECT_ROOT / "cache"
CHECKPOINT_ROOT = PROJECT_ROOT / "checkpoints"
RESULTS_ROOT = Path(os.environ.get("EOUP_RESULTS_ROOT", PROJECT_ROOT / "results"))  # override: smoke tests
THIRD_PARTY = PROJECT_ROOT / "third_party"
PANGAEA_ROOT = THIRD_PARTY / "pangaea-bench"
