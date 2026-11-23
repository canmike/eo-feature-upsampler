"""Step 1.9: inspect the RGB guidance image (D18) on a few validation chips per task.

    python scripts/step_1_9_rgb_check.py
"""

from __future__ import annotations

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from eoup.data.rgb import s2_rgb_uint8  # noqa: E402
from eoup.data.tasks import TASKS, TaskData  # noqa: E402
from eoup.paths import RESULTS_ROOT  # noqa: E402

N = 5


def main() -> None:
    tasks = [t for t in TASKS if TASKS[t].s2_modality]
    fig, axes = plt.subplots(2 * len(tasks), N, figsize=(2.2 * N, 4.4 * len(tasks)))
    rng = np.random.default_rng(0)
    stats = []
    for row, task in enumerate(tasks):
        data = TaskData(task, "val")
        picks = [i for i in rng.permutation(len(data)) if data[i].s2 is not None][:N]
        for col, i in enumerate(picks):
            chip = data[i]
            rgb = s2_rgb_uint8(chip.s2, data.spec.s2_bands)
            stats.append({"task": task, "mean_rgb": rgb.mean(), "saturated_frac": (rgb == 255).mean()})
            axes[2 * row, col].imshow(rgb.transpose(1, 2, 0))
            axes[2 * row + 1, col].imshow(chip.label, cmap="viridis", interpolation="nearest")
            for r in (2 * row, 2 * row + 1):
                axes[r, col].set_xticks([])
                axes[r, col].set_yticks([])
        axes[2 * row, 0].set_ylabel(f"{task}\nRGB", fontsize=8)
        axes[2 * row + 1, 0].set_ylabel("label", fontsize=8)
    fig.tight_layout()
    out = RESULTS_ROOT / "figures" / "step_1_9_rgb.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    import pandas as pd
    summary = pd.DataFrame(stats).groupby("task").mean()
    summary.to_csv(RESULTS_ROOT / "step_1_9_rgb_stats.csv")
    print(summary.round(3).to_string())
    print(f"-> {out}")


if __name__ == "__main__":
    main()
