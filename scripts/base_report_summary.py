"""Part 2c (R2, R3): tables of the TerraMind-base report, led by boundary F1 (docs/PART2C_PLAN.md).

For every task, subset and method with per-chip counts (CPU only):
  segmentation  boundary F1 at 1 and 2 px, boundary precision and recall (1 px), mIoU, mF1, and
                the main class's IoU and F1 (binary tasks)
  regression    RMSE, MAE, bias, RMSE per target quintile, R^2

Gains over bilinear for every method, and of ours over every method, with paired bootstrap 95%
intervals (one shared set of 1,000 chip resamples per task and subset, so every comparison is
paired). The patch-label oracles of step 1.7 (bilinear, and nearest = the best prediction without
upsampling) are added as reference rows. Methods without counts are skipped, so the script can
be re-run as Part 2c's experiments arrive.

    EOUP_ENCODER=base python scripts/base_report_summary.py [--split test|val] [--n-boot 1000]
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from eoup.data.cache import WindowCache
from eoup.data.tasks import TASKS
from eoup.data.windows import WINDOW
from eoup.encoders.terramind import ENCODER
from eoup.eval.bootstrap import resample_weights, resampled_scores
from eoup.eval.compare import NO_BOUNDARY, per_chip, scorer
from eoup.paths import CACHE_ROOT, RESULTS_ROOT

OUT = RESULTS_ROOT / "base_report"
OURS, DECODER_OURS = "ours_C_base", "upernet_ours"

# method -> (label, validation step); test steps are 2.9 (segmentation) / 2.10 (regression), 2.11 for the control
METHODS = {
    "nearest": ("No upsampling (nearest)", "1.4"),
    "bilinear": ("Bilinear", "1.4"),
    "guided_filter": ("Guided filter", "1.11"),
    "jbu": ("Joint bilateral upsampling", "1.11"),
    "anyup_paper": ("AnyUp (paper weights)", "1.10"),
    "anyup_multi": ("AnyUp (multi-backbone weights)", "1.10"),
    "naf": ("NAF", "1.13"),
    "ua": ("Upsample Anything", "1.13"),
    "jafar": ("JAFAR (trained for TerraMind-base)", "2.7"),
    "featup": ("FeatUp (trained for TerraMind-base)", "2.7"),
    "uplift": ("UPLiFT (trained for TerraMind-base)", "2.7"),
    "rawcat_linear": ("Raw-band concat, linear head", "1.12"),
    "rawcat_conv": ("Raw-band concat, conv head", "1.12"),
    OURS: ("Ours (C_base), linear head", "2b.C"),
    f"{OURS}_ctrl": ("Ours, another chip's guidance", None),
    "upernet": ("UPerNet", "2.12"),
    "upernet_raw": ("UPerNet + raw bands", "2.12"),
    DECODER_OURS: ("UPerNet + ours", "2.12"),
}
ORACLES = {"oracle_nearest": "Perfect patch labels, nearest", "oracle_bilinear": "Perfect patch labels, bilinear"}
SUBSETS = [("sen1floods11", "S2"), ("sen1floods11", "S1+S2"), ("sen1floods11", "S1"), ("mados", "S2"),
           ("hlsburnscars", "S2"), ("cashew", "S2"), ("sacrop", "S2"), ("ai4smallfarms", "S2"),
           ("biomassters", "S2"), ("biomassters", "S1+S2"), ("biomassters", "S1")]


def seg_metrics(task: str) -> list[str]:
    names = [] if task in NO_BOUNDARY else ["boundary_F1_1px", "boundary_F1_2px", "boundary_precision_1px",
                                            "boundary_recall_1px"]
    names += ["mIoU", "mF1"]
    return names + (["IoU_main", "F1_main"] if TASKS[task].main_class is not None else [])


REG_METRICS = ["RMSE", "MAE", "bias", "R2"] + [f"RMSE_q{k}" for k in range(5)]


def test_step(task: str, method: str) -> str:
    if method.endswith("_ctrl"):
        return "2.11"
    return "2.9" if TASKS[task].kind == "segmentation" else "2.10"


def oracle_counts(task: str, split: str, mode: str, chip_ids: list[str]) -> np.ndarray | None:
    """Step 1.7 per-chip counts (encoder-free run ids), aligned to ``chip_ids``; (1, n, K)."""
    name = f"step_1_7_{task}" + ("" if mode == "bilinear" else f"_{mode}") + ("" if split == "val" else f"_{split}")
    path = RESULTS_ROOT / "per_chip" / f"{name}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path).set_index("chip_id").reindex(chip_ids)
    assert not df.isna().any().any(), f"{name}: chips missing"
    return df.to_numpy(np.float64)[None]


def label_stats(task: str, split: str, chip_ids: list[str]) -> np.ndarray:
    """Per-chip [n, sum y, sum y^2] of the regression target over the scored pixels (whole chip,
    as RegScorer counts them), for R^2. Labels are encoder-independent (D49): read from the
    TerraMind-tiny cache."""
    cache = WindowCache(task, split, root=CACHE_ROOT / "part1")
    w, labels = cache.windows, cache.load("labels")
    stats = {}
    for _, g in w.groupby("chip_index", sort=True):
        h, ww = max(WINDOW, int(g.chip_h.iloc[0])), max(WINDOW, int(g.chip_w.iloc[0]))
        y = np.zeros((h, ww), np.float64)
        for win, y0, x0 in zip(g.window_id, g.y0, g.x0):
            y[y0:y0 + WINDOW, x0:x0 + WINDOW] = labels[win]
        stats[g.chip_id.iloc[0]] = [y.size, y.sum(), (y ** 2).sum()]
    return np.array([stats[c] for c in chip_ids])


def metric_fn(task: str, n_stats: int):
    """Scorer metrics from summed counts; for regression the last 3 entries are label stats (R^2)."""
    sc = scorer(task)
    if TASKS[task].kind == "segmentation":
        return sc.metrics

    def reg(counts: np.ndarray) -> dict[str, float]:
        m = sc.metrics(counts[:-n_stats])
        n, s, s2 = counts[-n_stats:]
        sse = counts[1]
        m["R2"] = 1 - sse / (s2 - s * s / n)
        return m
    return reg


def collect(task: str, subset: str, split: str) -> dict[str, np.ndarray]:
    """Counts (S, n, K) of every method present, on one chip order."""
    out, ids = {}, None
    for method, (_, val_step) in METHODS.items():
        step = test_step(task, method) if split == "test" else val_step
        if step is None:
            continue
        pc = per_chip(method, task, subset, step)
        if pc is None:
            continue
        if ids is None:
            ids = pc[0]
        assert pc[0] == ids, f"{method}: chip order differs"
        out[method] = pc[1]
    if ids is not None and TASKS[task].kind == "segmentation":
        for mode in ("nearest", "bilinear"):
            c = oracle_counts(task, split, mode, ids)
            if c is not None:
                out[f"oracle_{mode}"] = c
    if ids is not None and TASKS[task].kind == "regression":
        stats = label_stats(task, split, ids)
        out = {m: np.concatenate([c, np.broadcast_to(stats, (c.shape[0], *stats.shape))], axis=2) for m, c in out.items()}
    return out, ids


def summarize(task: str, subset: str, split: str, n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    counts, ids = collect(task, subset, split)
    if not counts:
        return pd.DataFrame(), pd.DataFrame()
    seg = TASKS[task].kind == "segmentation"
    names = seg_metrics(task) if seg else REG_METRICS
    fn = metric_fn(task, 0 if seg else 3)
    w = resample_weights(len(ids), n_boot)
    full = np.ones((1, len(ids)))
    boot = {m: resampled_scores(c, w, fn, names) for m, c in counts.items()}
    point = {m: resampled_scores(c, full, fn, names)[0] for m, c in counts.items()}
    sd = {m: np.std([[fn(c[s].sum(0))[k] for k in names] for s in range(c.shape[0])], axis=0) for m, c in counts.items()}
    scores = pd.DataFrame([{"task": task, "subset": subset, "split": split, "method": m, "seeds": counts[m].shape[0],
                            "metric": k, "value": point[m][j], "seed_sd": sd[m][j]}
                           for m in counts for j, k in enumerate(names)])
    pairs = [(m, "bilinear") for m in counts if m != "bilinear" and "bilinear" in counts]
    pairs += [(OURS, m) for m in counts if m not in (OURS, "bilinear") and OURS in counts]
    pairs += [(DECODER_OURS, m) for m in ("upernet", "upernet_raw") if DECODER_OURS in counts and m in counts]
    rows = []
    for a, b in pairs:
        d = boot[a] - boot[b]
        for j, k in enumerate(names):
            lo, hi = np.percentile(d[:, j], [2.5, 97.5])
            rows.append({"task": task, "subset": subset, "split": split, "method": a, "vs": b, "metric": k,
                         "score": point[a][j], "score_vs": point[b][j], "gain": point[a][j] - point[b][j],
                         "lo": lo, "hi": hi, "excludes_0": bool(lo > 0 or hi < 0)})
    return scores, pd.DataFrame(rows)


def label(m: str) -> str:
    return METHODS[m][0] if m in METHODS else ORACLES[m]


def fmt_gain(r) -> str:
    star = "*" if r.excludes_0 else ""
    return f"{r.gain:+.2f}{star} [{r.lo:+.2f}, {r.hi:+.2f}]"


def markdown(scores: pd.DataFrame, gains: pd.DataFrame, split: str) -> str:
    lines = [f"# TerraMind-base report tables ({split})", "",
             "Linear heads unless the method says otherwise; 3 seeds (seed mean), decoders 3 seeds, oracles from labels only.",
             "Gains: paired bootstrap over chips, 1,000 resamples, 95% intervals; * = interval excludes 0.", ""]
    for (task, subset), s in scores.groupby(["task", "subset"], sort=False):
        piv = s.pivot_table(index="method", columns="metric", values="value", sort=False)
        seg = TASKS[task].kind == "segmentation"
        cols = [c for c in (seg_metrics(task) if seg else REG_METRICS) if c in piv.columns]
        key = "boundary_F1_1px" if seg and task not in NO_BOUNDARY else ("mIoU" if seg else "RMSE")
        piv = piv[cols].sort_values(key, ascending=not seg)
        g = gains[(gains.task == task) & (gains.subset == subset) & (gains.vs == "bilinear")].set_index(["method", "metric"])
        lines += [f"## {task} {subset}", "", "| Method | " + " | ".join(cols) + f" | {key} vs bilinear |",
                  "| --- |" + " --- |" * (len(cols) + 1)]
        for m, r in piv.iterrows():
            gk = fmt_gain(g.loc[(m, key)]) if (m, key) in g.index else ""
            lines.append(f"| {label(m)} | " + " | ".join(f"{r[c]:.2f}" for c in cols) + f" | {gk} |")
        lines.append("")
    return "\n".join(lines)


def val_test_table() -> pd.DataFrame:
    """R3: the lead metric on validation and test for every method (agreement check)."""
    rows = []
    for split in ("val", "test"):
        f = OUT / f"scores_{split}.csv"
        if f.exists():
            rows.append(pd.read_csv(f))
    if len(rows) < 2:
        return pd.DataFrame()
    s = pd.concat(rows)
    s = s[s.metric.isin(["boundary_F1_1px", "mIoU", "RMSE"])]
    return s.pivot_table(index=["task", "subset", "metric", "method"], columns="split", values="value").reset_index()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args()
    assert ENCODER == "base", "set EOUP_ENCODER=base"
    os.makedirs(OUT, exist_ok=True)
    parts = [summarize(t, s, args.split, args.n_boot) for t, s in SUBSETS]
    scores = pd.concat([p[0] for p in parts], ignore_index=True)
    gains = pd.concat([p[1] for p in parts], ignore_index=True)
    scores.to_csv(OUT / f"scores_{args.split}.csv", index=False)
    gains.to_csv(OUT / f"gains_{args.split}.csv", index=False)
    (OUT / f"summary_{args.split}.md").write_text(markdown(scores, gains, args.split))
    vt = val_test_table()
    if not vt.empty:
        vt.to_csv(OUT / "val_vs_test.csv", index=False)
    print(f"wrote {OUT}: {scores.method.nunique()} methods, {len(gains)} gains")


if __name__ == "__main__":
    main()
