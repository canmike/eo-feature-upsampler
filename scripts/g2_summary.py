"""Gate G2 tables (test): the frozen run A against every method, and the five G2 conditions.

Writes results/g2/{scores,gains,conditions}.csv and results/g2/summary.md.
Thresholds fixed at G0 (D30): minimum gain over bilinear (Sen1Floods11 1.2 mIoU, MADOS 0.7 mIoU,
BioMassters 5.0 RMSE); against raw-band concatenation the 95% interval must lie above 0;
UPerNet margin 2 mIoU (BioMassters 5% of RMSE).

    python scripts/g2_summary.py                          # TerraMind-tiny, frozen run A (results/g2/)
    EOUP_ENCODER=base python scripts/g2_summary.py        # TerraMind-base, frozen C_base (results/g2_base/, D46)
"""

from __future__ import annotations

import json

import pandas as pd

from eoup.data.tasks import TASKS
from eoup.encoders.terramind import ENCODER_NAME, RUN_SUFFIX
from eoup.eval.compare import compare, metric_names, per_chip, scorer
from eoup.eval.records import load_metrics
from eoup.paths import RESULTS_ROOT

OUT = RESULTS_ROOT / f"g2{RUN_SUFFIX}"
OURS = "ours_C_base" if RUN_SUFFIX else "ours_A"     # the run frozen at step 2.8 (D37, D46)
MIN_GAIN = {"sen1floods11": 1.2, "mados": 0.7, "biomassters": 5.0}
PRIMARY_SEG = ["sen1floods11", "mados"]
RELEASED = ["anyup_paper", "anyup_multi", "naf", "ua"]
BASELINES = ["bilinear", "guided_filter", "jbu", "rawcat_linear", "rawcat_conv", *RELEASED]
UPERNET_MARGIN = 2.0
PART1_TASKS = [t for t, s in TASKS.items() if s.geobench is None]     # GEO-Bench: scripts/g2b_test_summary.py


def test_step(task: str, method: str) -> str:
    if method.endswith("_ctrl"):
        return "2.11"
    if method.startswith("ours_") and method.endswith("_conv"):
        return "2.12"
    return "2.9" if TASKS[task].kind == "segmentation" else "2.10"


def main_metric(task: str) -> tuple[str, int]:
    return ("RMSE", -1) if TASKS[task].kind == "regression" else ("mIoU", 1)


def gain(task: str, subset: str, a: str, b: str) -> dict | None:
    rows = compare(task, subset, a, b, step_a=test_step(task, a), step_b=test_step(task, b))
    return next((r for r in rows if r["metric"] == main_metric(task)[0]), None)


def scores_table() -> pd.DataFrame:
    rows = []
    for task in PART1_TASKS:
        for subset in TASKS[task].subsets:
            for method in [OURS, f"{OURS}_ctrl", f"{OURS}_conv", *BASELINES]:
                pc = per_chip(method, task, subset, test_step(task, method))
                if pc is None:
                    continue
                sc = scorer(task)
                for name in metric_names(task):
                    vals = [sc.metrics(pc[1][s].sum(0))[name] for s in range(pc[1].shape[0])]
                    rows.append({"task": task, "subset": subset, "method": method, "metric": name,
                                 "mean": sum(vals) / len(vals), "seeds": len(vals)})
    return pd.DataFrame(rows)


def decoder_scores() -> pd.DataFrame:
    m = load_metrics()
    m = m[(m.split == "test") & m.task.isin(PART1_TASKS) & m.method.isin(["upernet_frozen", "unet_scratch"]) & m.metric.isin(["mIoU", "RMSE"])]
    m = m[m.encoder.isin([ENCODER_NAME, "unet"])]
    return m[["task", "modality_subset", "method", "encoder", "metric", "value"]]


def conditions(scores: pd.DataFrame) -> list[dict]:
    out = []
    # 1. two primary segmentation tasks and BioMassters: over bilinear above the minimum gain, over rawcat_linear above 0
    for task in [*PRIMARY_SEG, "biomassters"]:
        _, sign = main_metric(task)
        for subset in TASKS[task].subsets:
            g_b, g_r = gain(task, subset, OURS, "bilinear"), gain(task, subset, OURS, "rawcat_linear")
            if g_b is None or g_r is None:
                continue
            lo_b = g_b["lo"] if sign > 0 else -g_b["hi"]
            lo_r = g_r["lo"] if sign > 0 else -g_r["hi"]
            out.append({"condition": 1, "task": task, "subset": subset,
                        "detail": f"vs bilinear {g_b['gain']:+.2f} [{g_b['lo']:+.2f}, {g_b['hi']:+.2f}] (min {MIN_GAIN[task]}); "
                                  f"vs raw-band {g_r['gain']:+.2f} [{g_r['lo']:+.2f}, {g_r['hi']:+.2f}]",
                        "pass": bool(lo_b > MIN_GAIN[task] and lo_r > 0)})
    # 2. no task/subset with a gain over bilinear entirely below zero
    for task in PART1_TASKS:
        _, sign = main_metric(task)
        for subset in TASKS[task].subsets:
            g = gain(task, subset, OURS, "bilinear")
            if g is not None:
                worse = g["hi"] < 0 if sign > 0 else g["lo"] > 0
                out.append({"condition": 2, "task": task, "subset": subset,
                            "detail": f"vs bilinear {g['gain']:+.2f} [{g['lo']:+.2f}, {g['hi']:+.2f}]", "pass": not worse})
    # 3. S2-only subset of each primary task: no interval entirely below zero against E0, NAF, Upsample Anything
    for task in [*PRIMARY_SEG, "biomassters"]:
        _, sign = main_metric(task)
        for base in RELEASED:
            g = gain(task, "S2", OURS, base)
            if g is not None:
                worse = g["hi"] < 0 if sign > 0 else g["lo"] > 0
                out.append({"condition": 3, "task": task, "subset": "S2", "vs": base,
                            "detail": f"{g['gain']:+.2f} [{g['lo']:+.2f}, {g['hi']:+.2f}]", "pass": not worse})
    # 4. at least one subset with S1 where it beats every released upsampler
    for task in [*PRIMARY_SEG, "biomassters"]:
        _, sign = main_metric(task)
        for subset in [s for s in TASKS[task].subsets if "S1" in s]:
            gs = [g for b in RELEASED if (g := gain(task, subset, OURS, b)) is not None]
            if gs:
                better = all((g["lo"] > 0) if sign > 0 else (g["hi"] < 0) for g in gs)
                out.append({"condition": 4, "task": task, "subset": subset,
                            "detail": "; ".join(f"{g['vs']} {g['gain']:+.2f} [{g['lo']:+.2f}, {g['hi']:+.2f}]" for g in gs),
                            "pass": better})
    # 5. ours + conv head within the margin of UPerNet, at lower memory or inference time
    dec = decoder_scores()
    for task, subset in (("sen1floods11", "S1+S2"), ("mados", "S2")):
        ours = scores[(scores.task == task) & (scores.subset == subset) & (scores.method == f"{OURS}_conv")
                      & (scores.metric == "mIoU")]
        up = dec[(dec.task == task) & (dec.method == "upernet_frozen") & (dec.encoder == ENCODER_NAME)]
        cost_path = RESULTS_ROOT / "runs" / f"step_2_12_cost_{task}_{subset.replace('+', '')}.json"
        cost = load_metrics()
        cost = cost[(cost.run_id == cost_path.stem)].set_index("metric")["value"] if cost_path.exists() else pd.Series(dtype=float)
        if len(ours) and len(up):
            o, u = float(ours["mean"].iloc[0]), float(up["value"].iloc[0])
            cheaper = bool(len(cost)) and (cost["ours_conv_ms_per_window"] < cost["upernet_ms_per_window"]
                                           or cost["ours_conv_peak_memory_gb"] < cost["upernet_peak_memory_gb"])
            detail = f"ours+conv {o:.2f} vs UPerNet {u:.2f} (margin {UPERNET_MARGIN})"
            if len(cost):
                detail += (f"; ms/window {cost['ours_conv_ms_per_window']:.2f} vs {cost['upernet_ms_per_window']:.2f}; "
                           f"peak GB {cost['ours_conv_peak_memory_gb']:.2f} vs {cost['upernet_peak_memory_gb']:.2f}")
            out.append({"condition": 5, "task": task, "subset": subset, "detail": detail,
                        "pass": bool(o >= u - UPERNET_MARGIN and cheaper)})
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    scores = scores_table()
    scores.to_csv(OUT / "scores.csv", index=False)
    gains = []
    for task in PART1_TASKS:
        for subset in TASKS[task].subsets:
            for base in [*BASELINES, f"{OURS}_ctrl"]:
                gains += compare(task, subset, OURS, base, step_a=test_step(task, OURS), step_b=test_step(task, base))
            gains += compare(task, subset, f"{OURS}_conv", "rawcat_conv", step_a="2.12",
                             step_b=test_step(task, "rawcat_conv"))
    gains = pd.DataFrame(gains)
    gains.to_csv(OUT / "gains.csv", index=False)
    cond = pd.DataFrame(conditions(scores))
    cond.to_csv(OUT / "conditions.csv", index=False)
    dec = decoder_scores()
    with open(OUT / "summary.md", "w") as f:
        f.write("# G2 tables (test)\n\n## Conditions\n\n" + cond.to_markdown(index=False) + "\n\n")
        piv = scores.pivot_table(index=["task", "subset", "metric"], columns="method", values="mean").round(2)
        f.write("## Test scores (seed mean)\n\n" + piv.to_markdown() + "\n\n")
        g = gains.assign(ci=gains.apply(lambda r: f"{r.gain:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]", axis=1))
        f.write("## Gains of ours_A (95% intervals)\n\n"
                + g.pivot_table(index=["task", "subset", "metric"], columns="vs", values="ci", aggfunc="first").to_markdown()
                + "\n\n## Decoder references (1 seed, PANGAEA evaluator)\n\n" + dec.round(2).to_markdown(index=False) + "\n")
    print((OUT / "summary.md").read_text())
    print(json.dumps({"conditions_passed": cond.groupby("condition")["pass"].all().to_dict()}, indent=1))


if __name__ == "__main__":
    main()
