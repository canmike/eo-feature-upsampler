"""Figures and tables of the Parts 1-2 and Part 2b write-up, from the committed result CSVs only.

    python scripts/make_paper_assets.py      # -> docs/paper/figures/*.png, docs/paper/tables/*.md

Figures (150 DPI): test gains over bilinear with 95% intervals (main metric; boundary F1).
Colors: the dataviz reference palette's categorical slot 1 marks our run; baselines use the
secondary text ink, and every row is labelled, so identity never depends on color.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eoup.data.tasks import TASKS  # noqa: E402
from eoup.eval.compare import compare  # noqa: E402
from eoup.paths import PROJECT_ROOT, RESULTS_ROOT  # noqa: E402

OUT = PROJECT_ROOT / "docs" / "paper"
OURS_COLOR, BASE_COLOR, INK, GRID, SURFACE = "#2a78d6", "#52514e", "#0b0b0b", "#e4e3df", "#fcfcfb"
NAMES = {"guided_filter": "Guided filter", "jbu": "Joint bilateral", "rawcat_linear": "Raw-band concat",
         "anyup_paper": "AnyUp (paper)", "anyup_multi": "AnyUp (multi)", "naf": "NAF",
         "ua": "Upsample Anything", "ours_A": "Ours"}
ORDER = list(NAMES)
MIN_GAIN = {"sen1floods11": 1.2, "mados": 0.7, "biomassters": 5.0}
TASK_NAMES = {"sen1floods11": "Sen1Floods11", "mados": "MADOS", "biomassters": "BioMassters",
              "hlsburnscars": "HLS Burn Scars", "ai4smallfarms": "AI4SmallFarms"}


def test_gains() -> pd.DataFrame:
    """Every method's test gain over bilinear (positive = better; RMSE sign flipped)."""
    rows = []
    for task in ("sen1floods11", "mados", "biomassters", "hlsburnscars"):
        for subset in TASKS[task].subsets:
            step = "2.10" if task == "biomassters" else "2.9"
            for m in ORDER:
                for row in compare(task, subset, m, "bilinear", step_a=step, step_b=step):
                    sign = -1 if row["metric"] == "RMSE" else 1
                    lo, hi = sorted((sign * row["lo"], sign * row["hi"]))
                    rows.append({**row, "gain": sign * row["gain"], "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def forest(ax, d: pd.DataFrame, title: str, xlabel: str, min_gain: float | None) -> None:
    d = d.set_index("method").reindex([m for m in ORDER if m in set(d.method)])
    y = np.arange(len(d))[::-1]
    for yi, (m, r) in zip(y, d.iterrows()):
        color = OURS_COLOR if m == "ours_A" else BASE_COLOR
        ax.plot([r.lo, r.hi], [yi, yi], color=color, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(r.gain, yi, "o", ms=7, color=color, mec=SURFACE, mew=1.5, zorder=3)
    ax.axvline(0, color=INK, lw=1, zorder=1)
    if min_gain is not None:
        ax.axvline(min_gain, color=BASE_COLOR, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.text(min_gain, len(d) - 0.4, " G0 minimum", color=BASE_COLOR, fontsize=7, va="bottom", ha="left")
    ax.set_yticks(y, [NAMES[m] for m in d.index], fontsize=8)
    for lbl in ax.get_yticklabels():
        if lbl.get_text() == "Ours":
            lbl.set_fontweight("bold")
    ax.set_ylim(-0.7, len(d) - 0.1)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_xlabel(xlabel, fontsize=8, color=BASE_COLOR)
    ax.tick_params(axis="x", labelsize=7, colors=BASE_COLOR)
    ax.tick_params(axis="y", length=0, colors=INK)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def fig_main(g: pd.DataFrame) -> None:
    panels = [("sen1floods11", "S2"), ("sen1floods11", "S1+S2"), ("sen1floods11", "S1"),
              ("mados", "S2"), ("biomassters", "S2"), ("biomassters", "S1+S2")]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), facecolor=SURFACE)
    for ax, (task, subset) in zip(axes.flat, panels):
        metric = "RMSE" if task == "biomassters" else "mIoU"
        d = g[(g.task == task) & (g.subset == subset) & (g.metric == metric)]
        xlabel = "RMSE reduction vs bilinear (Mg/ha)" if metric == "RMSE" else "mIoU gain vs bilinear"
        forest(ax, d, f"{TASK_NAMES[task]}, {subset}", xlabel, MIN_GAIN[task])
        ax.set_facecolor(SURFACE)
    fig.suptitle("Test gain over bilinear upsampling (linear heads, 3 seeds, 95% bootstrap intervals)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "fig_test_gains.png", dpi=150, facecolor=SURFACE)
    g.to_csv(OUT / "figures" / "fig_test_gains.csv", index=False)


def fig_boundary(g: pd.DataFrame) -> None:
    panels = [("sen1floods11", "S2"), ("sen1floods11", "S1+S2"), ("sen1floods11", "S1"), ("hlsburnscars", "S2")]
    fig, axes = plt.subplots(1, 4, figsize=(12, 2.9), facecolor=SURFACE)
    for ax, (task, subset) in zip(axes, panels):
        d = g[(g.task == task) & (g.subset == subset) & (g.metric == "boundary_F1_1px")]
        forest(ax, d, f"{TASK_NAMES[task]}, {subset}", "Boundary F1 gain (1 px)", None)
        ax.set_facecolor(SURFACE)
    fig.suptitle("Test boundary F1 gain over bilinear (95% bootstrap intervals)", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "fig_test_boundary_f1.png", dpi=150, facecolor=SURFACE)


def tables() -> None:
    t = OUT / "tables"
    # Part 1 diagnostics (validation)
    ceil = pd.read_csv(RESULTS_ROOT / "step_1_7_summary.csv").set_index("task")
    g0 = pd.read_csv(RESULTS_ROOT / "g0" / "scores.csv")
    rows = []
    for task, subset, metric in [("sen1floods11", "S2", "mIoU"), ("sen1floods11", "S1+S2", "mIoU"), ("sen1floods11", "S1", "mIoU"),
                                 ("mados", "S2", "mIoU"), ("hlsburnscars", "S2", "mIoU"), ("ai4smallfarms", "S2", "mIoU"),
                                 ("biomassters", "S2", "RMSE"), ("biomassters", "S1+S2", "RMSE")]:
        s = g0[(g0.task == task) & (g0.modality_subset == subset) & (g0.metric == metric)].set_index("method")["mean"]
        released = [m for m in ("anyup_paper", "anyup_multi", "naf", "ua") if m in s.index]
        best = (s[released].min() if metric == "RMSE" else s[released].max()) if released else np.nan
        c = ceil.loc[task, "RMSE_ceiling" if metric == "RMSE" else "mIoU_ceiling"]
        rows.append({"Task": f"{TASK_NAMES[task]} {subset}", "Metric": metric, "1.7 ceiling (patch-perfect + bilinear)": c,
                     "Bilinear": s.get("bilinear"), "Best released upsampler": best,
                     "Raw-band concat (linear)": s.get("rawcat_linear"), "Raw-band concat (conv)": s.get("rawcat_conv"),
                     "1.8 bound (averaging upsampler)": s.get("reachability_anyup")})
    pd.DataFrame(rows).round(2).to_markdown(t / "tab_part1_diagnostics.md", index=False)
    # Step 2.5/2.6 selection (validation)
    pd.read_csv(RESULTS_ROOT / "g1" / "selection.csv").round(2).to_markdown(t / "tab_selection.md", index=False)
    # Test: all methods, main metric and boundary F1 (seed means)
    s = pd.read_csv(RESULTS_ROOT / "g2" / "scores.csv")
    s = s[s.metric.isin(["mIoU", "RMSE", "boundary_F1_1px"])]
    piv = s.pivot_table(index=["task", "subset", "metric"], columns="method", values="mean").round(2)
    piv[[c for c in ["bilinear", "guided_filter", "jbu", "rawcat_linear", "anyup_paper", "anyup_multi", "naf", "ua",
                     "ours_A", "ours_A_ctrl", "rawcat_conv", "ours_A_conv"] if c in piv.columns]].to_markdown(t / "tab_test_scores.md")
    pd.read_csv(RESULTS_ROOT / "g2" / "conditions.csv").to_markdown(t / "tab_g2_conditions.md", index=False)


def ci(row: pd.Series) -> str:
    star = "*" if row.lo > 0 or row.hi < 0 else ""
    return f"{row.gain:+.2f}{star} [{row.lo:+.2f}, {row.hi:+.2f}]"


def part2b_tables() -> None:
    """Part 2b (test): trained literature upsamplers, GEO-Bench, TerraMind-base (D40-D47)."""
    t = OUT / "tables"
    main_metrics = ["mIoU", "RMSE"]
    # trained literature upsamplers vs bilinear and run A vs each (TerraMind-tiny, test)
    g = pd.read_csv(RESULTS_ROOT / "g2b_test" / "gains.csv")
    g = g[g.metric.isin(main_metrics) & ~g.task.isin(["cashew", "sacrop", "ai4smallfarms"])]
    g = g[((g.comparison == "vs_bilinear") & g.method.isin(["jafar", "featup", "uplift", "ours_A"]))
          | g.comparison.isin(["ours_vs_jafar", "ours_vs_featup", "ours_vs_uplift"])]
    g = g.assign(ci=g.apply(ci, axis=1), col=g.comparison.where(g.comparison != "vs_bilinear", g.method + " vs bilinear"))
    g.pivot_table(index=["task", "subset", "metric"], columns="col", values="ci", aggfunc="first").to_markdown(
        t / "tab_trained_upsamplers.md")
    # GEO-Bench: absolute test mIoU and boundary F1, both encoders, decoder references
    from eoup.eval.records import load_metrics
    m = load_metrics()
    m = m[(m.split == "test") & m.task.isin(["cashew", "sacrop"]) & m.metric.isin(["mIoU", "boundary_F1_1px"])]
    m.groupby(["encoder", "method", "task", "metric"]).value.mean().unstack(["task", "metric"]).round(2).to_markdown(
        t / "tab_geobench_test.md")
    for enc in ("", "_base"):
        pd.read_csv(RESULTS_ROOT / f"g2b_test{enc}" / "geobench.csv").to_markdown(t / f"tab_geobench_rule{enc}.md", index=False)
    # TerraMind-base: selection (validation), test scores and G2 conditions
    pd.read_csv(RESULTS_ROOT / "g1_base" / "selection.csv").round(2).to_markdown(t / "tab_selection_base.md", index=False)
    s = pd.read_csv(RESULTS_ROOT / "g2_base" / "scores.csv")
    s = s[s.metric.isin([*main_metrics, "boundary_F1_1px"])]
    s.pivot_table(index=["task", "subset", "metric"], columns="method", values="mean").round(2).to_markdown(
        t / "tab_test_scores_base.md")
    pd.read_csv(RESULTS_ROOT / "g2_base" / "conditions.csv").to_markdown(t / "tab_g2_conditions_base.md", index=False)


def main() -> None:
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    g = test_gains()
    fig_main(g)
    fig_boundary(g)
    tables()
    part2b_tables()
    print("written:", sorted(p.name for p in (OUT / "figures").iterdir()), sorted(p.name for p in (OUT / "tables").iterdir()))


if __name__ == "__main__":
    main()
