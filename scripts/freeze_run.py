"""Step 2.8: freeze the run chosen at a G1 gate (checkpoint and saved linear heads, by sha256).

    EOUP_ENCODER=base python scripts/freeze_run.py --run C_base --config configs/part2b/C_base.yaml \
        --selected-by "step 2.5 rule on validation (results/g1_base/selection.csv); G1-base approved by the PI (D46)"

Writes results/step_2_8_freeze{RUN_SUFFIX}.json. The test script loads the same files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

import torch

from eoup.encoders.terramind import RUN_SUFFIX
from eoup.eval.head_runs import HEADS_DIR
from eoup.paths import CHECKPOINT_ROOT, PROJECT_ROOT, RESULTS_ROOT


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout.strip()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, help="run id under checkpoints/part2/")
    p.add_argument("--config", required=True)
    p.add_argument("--selected-by", required=True)
    args = p.parse_args()
    ckpt = CHECKPOINT_ROOT / "part2" / args.run / "last.pt"
    method = f"ours_{args.run}"
    heads = sorted(HEADS_DIR.glob(f"*_{method}{RUN_SUFFIX}.pt"))
    assert heads, f"no saved heads for {method}"
    record = {
        "step": "2.8",
        "frozen": method,
        "date": datetime.now().isoformat(timespec="seconds"),
        "upsampler": {"path": str(ckpt.relative_to(PROJECT_ROOT)), "sha256": sha256(ckpt),
                      "steps": torch.load(ckpt, map_location="cpu", weights_only=False).get("step"),
                      "config": args.config},
        "linear_heads": {h.name: sha256(h) for h in heads},
        "selected_by": args.selected_by,
        "git": {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))},
    }
    out = RESULTS_ROOT / f"step_2_8_freeze{RUN_SUFFIX}.json"
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
