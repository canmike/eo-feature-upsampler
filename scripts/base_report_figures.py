"""Part 2c (R4): figures of the TerraMind-base report, drawn from ``results/base_report/*.csv``
(written by ``scripts/base_report_summary.py``) and saved next to them as 150 DPI PNGs.

  fig_bf1_<split>.png        boundary F1 (1 px) of every method per task; ours highlighted, the
                             best prediction without upsampling (perfect patch labels) as a line
  fig_bf1_vs_miou_<split>.png  gain over bilinear in boundary F1 against the gain in mIoU (linear heads)
  fig_biomass_quintiles_<split>.png  BioMassters RMSE per target quintile

Colours: our method in the first categorical slot, every other method neutral grey; the
quintile figure uses the first three slots of the reference palette (validated all-pairs,
light mode), with direct labels.

    python scripts/base_report_figures.py [--split test]
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import pandas as pd  # noqa: E402

from eoup.eval.base_report import DECODER_OURS, OURS, OUT, label  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, TEXT, TEXT2, GRID = "#9a9a9a", "#191919", "#666666", "#e6e6e6"
BF1_PANELS = [("sen1floods11", "S2", "Sen1Floods11, S2"), ("sen1floods11", "S1+S2", "Sen1Floods11, S1+S2"),
              ("hlsburnscars", "S2", "HLS Burn Scars"), ("cashew", "S2", "GEO-Bench cashew"),
              ("sacrop", "S2", "GEO-Bench SA-crop"),
              # Part 2d (D52): GEO-Bench-2
              ("fotw", "S2", "Fields of The World"), ("kurosiwo", "S1", "Kuro Siwo, S1"),
              ("cloudsen12", "S2", "CloudSEN12"), ("pastis", "S2", "PASTIS (128 px)")]
COLS = 5
HIGHLIGHT = {OURS: BLUE, DECODER_OURS: BLUE}

plt.rcParams.update({"font.size": 8, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 150, "savefig.bbox": "tight"})


def panel_grid(height: float, **kw) -> tuple[plt.Figure, list[plt.Axes]]:
    """Rows of ``COLS`` panels, one per task in ``BF1_PANELS``; unused cells hidden."""
    rows = -(-len(BF1_PANELS) // COLS)
    fig, axes = plt.subplots(rows, COLS, figsize=(3.0 * COLS, height * rows), squeeze=False, **kw)
    for ax in axes.flat[len(BF1_PANELS):]:
        ax.set_visible(False)
    return fig, list(axes.flat[:len(BF1_PANELS)])


def bf1_figure(scores: pd.DataFrame, split: str) -> None:
    fig, axes = panel_grid(4.2, sharex=True)
    for ax, (task, subset, title) in zip(axes, BF1_PANELS):
        s = scores[(scores.task == task) & (scores.subset == subset) & (scores.metric == "boundary_F1_1px")]
        oracle = s[s.method == "oracle_nearest"].value
        s = s[~s.method.str.startswith("oracle")].sort_values("value")
        colors = [HIGHLIGHT.get(m, GREY) for m in s.method]
        ax.hlines(range(len(s)), 0, s.value, color=colors, lw=2)
        ax.scatter(s.value, range(len(s)), color=colors, s=22, zorder=3, edgecolor="white", linewidth=1)
        ax.set_yticks(range(len(s)), [label(m) for m in s.method], fontsize=7)
        for t, m in zip(ax.get_yticklabels(), s.method):
            t.set_color(TEXT if m in HIGHLIGHT else TEXT2)
        if len(oracle):
            ax.axvline(oracle.iloc[0], color=TEXT, ls="--", lw=1)
        for y, (m, v) in enumerate(zip(s.method, s.value)):
            if m in HIGHLIGHT:
                ax.annotate(f"{v:.1f}", (v, y), xytext=(5, 0), textcoords="offset points", va="center",
                            fontsize=7, color=TEXT, bbox={"boxstyle": "square,pad=0.1", "fc": "white", "ec": "none"})
        ax.set_title(title, fontsize=9, color=TEXT, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("Boundary F1, 1 px")
        ax.xaxis.set_tick_params(labelbottom=True)
    fig.suptitle(f"Boundary F1 of each method, TerraMind-base ({split}; linear heads unless named)", fontsize=10,
                 color=TEXT, x=0.01, ha="left")
    handles = [Line2D([], [], color=BLUE, marker="o", lw=2, label="Ours"),
               Line2D([], [], color=GREY, marker="o", lw=2, label="Other methods"),
               Line2D([], [], color=TEXT, ls="--", lw=1, label="Best prediction without upsampling (perfect patch labels)")]
    fig.legend(handles=handles, loc="upper right", ncol=3, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.05 / len(axes) * COLS))
    fig.savefig(OUT / f"fig_bf1_{split}.png")
    plt.close(fig)


def bf1_vs_miou_figure(gains: pd.DataFrame, split: str) -> None:
    g = gains[gains.vs == "bilinear"]
    fig, axes = panel_grid(3.0)
    for i, (ax, (task, subset, title)) in enumerate(zip(axes, BF1_PANELS)):
        s = g[(g.task == task) & (g.subset == subset)].pivot_table(index="method", columns="metric", values="gain")
        s = s.drop(index=[m for m in s.index if m.startswith(("oracle", "upernet"))], errors="ignore")  # linear heads only
        if s.empty or "boundary_F1_1px" not in s:
            continue
        colors = [HIGHLIGHT.get(m, GREY) for m in s.index]
        ax.scatter(s.mIoU, s.boundary_F1_1px, color=colors, s=24, edgecolor="white", linewidth=1, zorder=3)
        for m, r in s.iterrows():
            if m in HIGHLIGHT:
                ax.annotate(label(m).split(",")[0], (r.mIoU, r.boundary_F1_1px), fontsize=6.5, color=TEXT,
                            xytext=(4, 2), textcoords="offset points")
        ax.axhline(0, color=TEXT2, lw=0.6)
        ax.axvline(0, color=TEXT2, lw=0.6)
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(title, fontsize=9, color=TEXT, loc="left")
        ax.set_xlabel("mIoU gain over bilinear")
        if i % COLS == 0:
            ax.set_ylabel("Boundary F1 gain over bilinear")
    fig.tight_layout()
    fig.savefig(OUT / f"fig_bf1_vs_miou_{split}.png")
    plt.close(fig)


def quintile_figure(scores: pd.DataFrame, split: str) -> None:
    series = [("bilinear", ORANGE), (OURS, BLUE), ("rawcat_conv", AQUA)]
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.0), sharey=True)
    for ax, subset in zip(axes, ("S2", "S1+S2")):
        s = scores[(scores.task == "biomassters") & (scores.subset == subset) & scores.metric.str.startswith("RMSE_q")]
        for method, color in series:
            v = s[s.method == method].sort_values("metric")
            if v.empty:
                continue
            ax.plot(range(1, 6), v.value, color=color, lw=2, marker="o", ms=5, mec="white", mew=1)
            ax.annotate(label(method).replace(" (C_base)", ""), (5, v.value.iloc[-1]), fontsize=6.5, color=TEXT,
                        xytext=(5, 0), textcoords="offset points", va="center")
        ax.set_xticks(range(1, 6), ["1 (lowest)", "2", "3", "4", "5 (highest)"])
        ax.set_xlabel("Biomass quintile (edges from validation labels)")
        ax.set_title(f"BioMassters, {subset}", fontsize=9, color=TEXT, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlim(0.7, 6.6)
    axes[0].set_ylabel("RMSE (Mg/ha)")
    fig.tight_layout()
    fig.savefig(OUT / f"fig_biomass_quintiles_{split}.png")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", default="test", choices=["val", "test"])
    args = p.parse_args()
    scores = pd.read_csv(OUT / f"scores_{args.split}.csv")
    gains = pd.read_csv(OUT / f"gains_{args.split}.csv")
    bf1_figure(scores, args.split)
    bf1_vs_miou_figure(gains, args.split)
    quintile_figure(scores, args.split)
    print(f"figures written to {OUT}")


if __name__ == "__main__":
    main()
