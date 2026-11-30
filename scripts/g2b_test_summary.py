"""Part 2b test tables (D44, D46): every method on the GEO-Bench tasks, and the trained literature upsamplers.

  TerraMind-tiny (frozen run A):  all tasks; trained literature upsamplers (step 2.7) included;
                                  G2 condition 3 re-checked against them
  TerraMind-base (frozen C_base): GEO-Bench tasks (Part 1 tasks: scripts/g2_summary.py)

Outputs (results/g2b_test{_base}/):
  gains.csv       every method vs bilinear; ours vs each trained method and vs raw-band
                  concatenation (paired bootstrap, 3 seeds, 95% intervals), main metric + boundary F1
  geobench.csv    G2 condition 1 rule on GEO-Bench: gain over bilinear with its lower bound above
                  the G0-rule minimum (results/g2b_ab/min_gain.csv), and above 0 over raw-band
                  concatenation (linear)
  condition3.csv  (tiny) S2 subset of each primary task: ours not significantly worse than a trained method
  decoders.csv    UPerNet / UNet references on test (1 seed)

    python scripts/g2b_test_summary.py
    EOUP_ENCODER=base python scripts/g2b_test_summary.py
"""

from __future__ import annotations

import pandas as pd

from eoup.data.tasks import TASKS
from eoup.encoders.terramind import ENCODER_NAME, RUN_SUFFIX
from eoup.eval.compare import compare
from eoup.eval.records import load_metrics
from eoup.paths import RESULTS_ROOT

OUT = RESULTS_ROOT / f"g2b_test{RUN_SUFFIX}"
OURS = "ours_C_base" if RUN_SUFFIX else "ours_A"
GEOBENCH = [t for t, s in TASKS.items() if s.geobench]
TRAINED = [] if RUN_SUFFIX else ["jafar", "featup", "uplift"]
METHODS = ["guided_filter", "jbu", "rawcat_linear", "rawcat_conv", "anyup_paper", "anyup_multi", "naf", "ua", *TRAINED, OURS]
TASK_LIST = list(TASKS) if TRAINED else GEOBENCH
PRIMARY = ["sen1floods11", "mados", "biomassters"]


def step(task: str) -> str:
    return "2.9" if TASKS[task].kind == "segmentation" else "2.10"


def cmp(task: str, subset: str, a: str, b: str, kind: str) -> list[dict]:
    return [{**r, "comparison": kind} for r in compare(task, subset, a, b, step_a=step(task), step_b=step(task))]


def main_row(rows: list[dict], task: str) -> dict | None:
    name = "mIoU" if TASKS[task].kind == "segmentation" else "RMSE"
    return next((r for r in rows if r["metric"] == name), None)


def fmt(r: dict) -> str:
    return f"{r['gain']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in TASK_LIST:
        for subset in TASKS[task].subsets:
            for m in METHODS:
                rows += cmp(task, subset, m, "bilinear", "vs_bilinear")
            for m in (*TRAINED, "rawcat_linear"):
                rows += cmp(task, subset, OURS, m, f"ours_vs_{m}")
    gains = pd.DataFrame(rows)
    gains.to_csv(OUT / "gains.csv", index=False)

    mins = pd.read_csv(RESULTS_ROOT / "g2b_ab" / "min_gain.csv").set_index("task")
    geo = []
    for task in GEOBENCH:
        b = main_row(cmp(task, "S2", OURS, "bilinear", ""), task)
        r = main_row(cmp(task, "S2", OURS, "rawcat_linear", ""), task)
        best = max((main_row(cmp(task, "S2", m, "bilinear", ""), task) or {"gain": float("-inf"), "method": m}
                    for m in METHODS if m != OURS), key=lambda x: x["gain"])
        geo.append({"task": task, "ours": OURS, "vs_bilinear": fmt(b), "min_gain": mins.loc[task, "min_gain"],
                    "vs_rawcat_linear": fmt(r), "pass": bool(b["lo"] > mins.loc[task, "min_gain"] and r["lo"] > 0),
                    "best_other": best["method"], "best_other_vs_bilinear": fmt(best)})
    geo = pd.DataFrame(geo)
    geo.to_csv(OUT / "geobench.csv", index=False)

    cond3 = []
    for task in PRIMARY if TRAINED else []:
        sign = 1 if TASKS[task].kind == "segmentation" else -1
        for m in TRAINED:
            r = main_row(cmp(task, "S2", OURS, m, ""), task)
            worse = r["hi"] < 0 if sign > 0 else r["lo"] > 0
            cond3.append({"task": task, "subset": "S2", "vs": m, "gain": fmt(r), "pass": not worse})
    cond3 = pd.DataFrame(cond3)
    if len(cond3):
        cond3.to_csv(OUT / "condition3.csv", index=False)

    dec = load_metrics()
    dec = dec[(dec.split == "test") & dec.method.isin(["upernet_frozen", "unet_scratch"]) & dec.task.isin(GEOBENCH)
              & dec.encoder.isin([ENCODER_NAME, "terramind_tiny", "unet"]) & dec.metric.isin(["mIoU", "boundary_F1_1px"])]
    dec = dec[["task", "method", "encoder", "metric", "value"]]
    dec.to_csv(OUT / "decoders.csv", index=False)

    g = gains[gains.metric.isin(["mIoU", "RMSE", "boundary_F1_1px"])]
    g = g.assign(ci=g.apply(fmt, axis=1), col=g.comparison.where(g.comparison != "vs_bilinear", "vs_bilinear:" + g.method))
    with open(OUT / "summary.md", "w") as f:
        f.write(f"# Part 2b test tables ({ENCODER_NAME}, frozen {OURS})\n\n## GEO-Bench, condition-1 rule\n\n"
                + geo.to_markdown(index=False) + "\n\n")
        if len(cond3):
            f.write("## G2 condition 3 vs trained upsamplers (S2)\n\n" + cond3.to_markdown(index=False) + "\n\n")
        f.write("## Gains (95% intervals)\n\n"
                + g.pivot_table(index=["task", "subset", "metric"], columns="col", values="ci", aggfunc="first").to_markdown()
                + "\n\n## Decoder references (test, 1 seed)\n\n" + dec.round(2).to_markdown(index=False) + "\n")
    print((OUT / "summary.md").read_text())


if __name__ == "__main__":
    main()
