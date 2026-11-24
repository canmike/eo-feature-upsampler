"""J3: Part 1 heads for one task (steps 1.4, 1.10, 1.12, 1.13) and the evaluation-only
steps 1.8 and 1.11, which use the step 1.4 (bilinear) heads.

Every method x modality subset trains its heads for all seeds at once, then evaluates them
on the validation chips (sliding windows, D3) and writes one run record per seed with
per-chip counts.

    python scripts/train_heads.py --task mados                    # all methods + 1.8 + 1.11
    python scripts/train_heads.py --task biomassters --subsets S1 --methods rawcat_conv --no-post
    python scripts/train_heads.py --task sen1floods11 --subsets S1 --post-only   # 1.8 + 1.11 from saved heads
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from eoup.baselines.filters import guided_filter, joint_bilateral_upsampling
from eoup.data.cache import subset_key
from eoup.data.tasks import TASKS
from eoup.data.windows import WINDOW
from eoup.eval.heads import HeadConfig, LinearHeads, train_conv_heads, train_linear_heads, train_linear_heads_full
from eoup.eval.part1 import (DEVICE, FeatureSource, TrainSet, ValSet, anyup_window_mask, evaluate, make_scorer,
                             raw_channels, subset_rows)
from eoup.eval.records import RunRecord
from eoup.paths import CHECKPOINT_ROOT, RESULTS_ROOT
from eoup.upsamplers.released import bilinear

METHOD_STEP = {
    "bilinear": "1.4", "bilinear_full": "1.4",
    "anyup_paper": "1.10", "anyup_multi": "1.10", "anyup_paper_ctrl": "1.10", "anyup_multi_ctrl": "1.10",
    "rawcat_linear": "1.12", "rawcat_conv": "1.12",
    "naf": "1.13", "ua": "1.13",
}
CACHED = ("anyup_paper", "anyup_multi", "anyup_paper_ctrl", "anyup_multi_ctrl", "naf", "ua")
HEADS_DIR = CHECKPOINT_ROOT / "part1_heads"
GUIDED_GRID = [(r, eps) for r in (2, 4, 8, 16) for eps in (1e-4, 1e-3, 1e-2, 1e-1)]
JBU_GRID = [(ss, sr) for ss in (0.5, 1.0, 2.0) for sr in (0.05, 0.1, 0.2, 0.4)]


def available_methods(ts: TrainSet) -> list[str]:
    methods = ["bilinear", "bilinear_full", "rawcat_linear", "rawcat_conv"]
    return methods + [m for m in CACHED if ts.cache.exists(f"up_{m}_{subset_key(ts.subset)}")]


def method_step(method: str, default: str | None) -> str:
    """Plan step of a method; our Part 2 runs take the step given on the command line."""
    if method in METHOD_STEP:
        return METHOD_STEP[method]
    assert default is not None, f"--step is required for {method}"
    return default


def primary_metric(spec) -> tuple[str, int]:
    """Metric used to pick filter settings, and its sign (+1 higher is better)."""
    return ("mIoU", 1) if spec.kind == "segmentation" else ("RMSE", -1)


def write_runs(task: str, subset: str, method: str, step: str, seeds: list[int], chip_ids: list[str],
               counts: np.ndarray, scorer, config: dict) -> float:
    """One run record per seed; returns the seed-mean primary metric."""
    name, _ = primary_metric(TASKS[task])
    values = []
    for i, seed in enumerate(seeds):
        run = RunRecord(run_id=f"step_{step.replace('.', '_')}_{method}_{task}_{subset_key(subset)}_s{seed}",
                        step=step, method=method, encoder="terramind_tiny", seed=seed, config=config)
        metrics = scorer.metrics(counts[i].sum(0))
        run.add_metrics(task, "val", subset, metrics)
        run.write_per_chip(chip_ids, counts[i], scorer.column_names())
        run.finish()
        values.append(metrics[name])
    return float(np.mean(values))


def train_and_evaluate(method: str, ts: TrainSet, val: ValSet, scorer, seeds: list[int], cfg: HeadConfig):
    spec, subset = ts.spec, ts.subset
    seg = spec.kind == "segmentation"
    out_dim = spec.num_classes if seg else 1
    full_valid = (ts.labels != spec.ignore_index) if seg else torch.isfinite(ts.labels)
    src = FeatureSource(val, method, subset)
    if method == "bilinear_full":
        heads = train_linear_heads_full(ts.feats, ts.labels, full_valid, out_dim, spec.kind, seeds, cfg)
        predict = lambda rows: heads(src(rows))  # noqa: E731
    elif method == "rawcat_conv":
        raw = ts.raw_all()
        make = lambda idx: torch.cat([bilinear(ts.feats[idx].float(), (WINDOW, WINDOW)), raw[idx].float()], 1)  # noqa: E731
        heads = train_conv_heads(make, ts.labels, full_valid, ts.feats.shape[1] + raw_channels(spec, subset),
                                 out_dim, spec.kind, seeds, cfg)
        del raw

        def predict(rows):
            with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
                return heads.shared(torch.cat([src(rows), src.raw(rows)], 1)).float()
    else:
        y, valid = ts.sampled_labels
        x = ts.bilinear_sampled() if method in ("bilinear", "rawcat_linear") else ts.cached_sampled(method)
        if method == "rawcat_linear":
            x = torch.cat([x, ts.raw_sampled()], -1)
        heads = train_linear_heads(x, y, valid, out_dim, spec.kind, seeds, cfg)
        del x
        if method == "rawcat_linear":
            predict = lambda rows: heads(torch.cat([src(rows), src.raw(rows)], 1))  # noqa: E731
        else:
            predict = lambda rows: heads(src(rows))  # noqa: E731
    with torch.no_grad():
        chip_ids, counts = evaluate(val, subset_rows(val.windows, subset), predict, len(seeds), scorer)
    return heads, chip_ids, counts


# ---------------------------------------------------------------- step 1.11: classical filters
def patch_scores(heads: LinearHeads, val: ValSet, subset: str, rows: np.ndarray, seg: bool) -> torch.Tensor:
    """Step 1.4 heads applied to every patch: (B, S*K, 14, 14) probabilities (seg) or values."""
    feats = torch.from_numpy(val.feats[subset][rows].astype(np.float32)).to(DEVICE)
    s = heads(feats)                                                 # (S, B, K, 14, 14)
    if seg:
        s = s.softmax(2)
    return s.transpose(0, 1).flatten(1, 2)


def run_filters(task: str, subset: str, heads: LinearHeads, val: ValSet, scorer, seeds: list[int]) -> None:
    spec = TASKS[task]
    seg = spec.kind == "segmentation"
    src = FeatureSource(val, "bilinear", subset)
    rows = subset_rows(val.windows, subset)
    name, sign = primary_metric(spec)
    n_s = len(seeds)

    def make_predict(family: str, a: float, b: float):
        def predict(r):
            scores = patch_scores(heads, val, subset, r, seg)
            guide = src.guidance(r)
            if family == "guided_filter":
                out = guided_filter(bilinear(scores, (WINDOW, WINDOW)), guide, int(a), b)
            else:
                out = joint_bilateral_upsampling(scores, guide, a, b)
            return out.view(len(r), n_s, -1, WINDOW, WINDOW).transpose(0, 1)
        return predict

    grid_rows = []
    for family, grid in (("guided_filter", GUIDED_GRID), ("jbu", JBU_GRID)):
        best = None
        for a, b in grid:
            with torch.no_grad():
                chip_ids, counts = evaluate(val, rows, make_predict(family, a, b), n_s, scorer)
            value = float(np.mean([scorer.metrics(counts[i].sum(0))[name] for i in range(n_s)]))
            grid_rows.append({"task": task, "subset": subset, "filter": family, "param_a": a, "param_b": b, name: value})
            if best is None or sign * value > sign * best[0]:
                best = (value, a, b, chip_ids, counts)
        value, a, b, chip_ids, counts = best
        write_runs(task, subset, family, "1.11", seeds, chip_ids, counts, scorer,
                   {"params": {"a": a, "b": b}, "grid": grid, "selected_on": "val"})
        print(f"  1.11 {family:13s} {subset:6s} best a={a} b={b}: {name}={value:.3f}", flush=True)
    out = RESULTS_ROOT / "step_1_11_grid"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(grid_rows).to_csv(out / f"{task}_{subset_key(subset)}.csv", index=False)


# ---------------------------------------------------------------- step 1.8: reachability bound
def window_index() -> torch.Tensor:
    """(224*224, 25) indices of the patches in AnyUp's window of each pixel, -1 padded."""
    mask = anyup_window_mask()
    idx = torch.full((mask.shape[0], 25), -1, dtype=torch.long, device=DEVICE)
    counts = mask.sum(1)
    assert counts.max() <= 25
    order = torch.argsort(mask.int(), dim=1, descending=True, stable=True)[:, :25]
    keep = torch.arange(25, device=DEVICE)[None] < counts[:, None]
    idx[keep] = order[keep]
    return idx


def run_reachability(task: str, subset: str, heads: LinearHeads, val: ValSet, scorer, seeds: list[int]) -> None:
    spec = TASKS[task]
    seg = spec.kind == "segmentation"
    win = window_index()                                             # (P, 25)
    present = win >= 0
    n_s = len(seeds)

    def predict(r):
        feats = torch.from_numpy(val.feats[subset][r].astype(np.float32)).to(DEVICE)
        patch = heads(feats)                                         # (S, B, K, 14, 14)
        up = bilinear(patch.flatten(0, 1), (WINDOW, WINDOW)).view(n_s, len(r), -1, WINDOW, WINDOW)
        label = torch.from_numpy(val.arrays["labels"][r].astype(np.int64 if seg else np.float32)).to(DEVICE)
        flat_label = label.flatten(1)                                # (B, P)
        if seg:
            patch_cls = patch.argmax(2).flatten(2)                   # (S, B, 196)
            in_win = patch_cls[:, :, win.clamp(min=0)]               # (S, B, P, 25)
            reach = ((in_win == flat_label[None, :, :, None]) & present).any(-1)
            reach &= flat_label[None] != spec.ignore_index
            pred = torch.where(reach, flat_label[None], up.argmax(2).flatten(2))
            k = spec.num_classes
            return F.one_hot(pred.clamp(0, k - 1), k).permute(0, 1, 3, 2).reshape(n_s, len(r), k, WINDOW, WINDOW).float()
        vals = patch[:, :, 0].flatten(2)[:, :, win.clamp(min=0)]    # (S, B, P, 25)
        lo = torch.where(present, vals, torch.inf).amin(-1)
        hi = torch.where(present, vals, -torch.inf).amax(-1)
        clipped = torch.minimum(torch.maximum(flat_label[None], lo), hi)
        return clipped.view(n_s, len(r), 1, WINDOW, WINDOW)

    with torch.no_grad():
        chip_ids, counts = evaluate(val, subset_rows(val.windows, subset), predict, n_s, scorer, batch=8)
    value = write_runs(task, subset, "reachability_anyup", "1.8", seeds, chip_ids, counts, scorer,
                       {"window": "AnyUp window_ratio=0.1 (<=5x5 patches)", "head": "step 1.4 bilinear"})
    print(f"  1.8 reachability {subset:6s}: {primary_metric(spec)[0]}={value:.3f}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True, choices=list(TASKS))
    p.add_argument("--subsets", nargs="*")
    p.add_argument("--methods", nargs="*", help="default: all methods cached for the subset")
    p.add_argument("--exclude", nargs="*", default=[])
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--no-post", action="store_true", help="skip steps 1.8 and 1.11")
    p.add_argument("--post-only", action="store_true", help="only steps 1.8 and 1.11, from the saved bilinear heads")
    p.add_argument("--step", help="plan step recorded for methods outside Part 1 (our runs, e.g. 2.4)")
    args = p.parse_args()
    spec = TASKS[args.task]
    cfg = HeadConfig(epochs=args.epochs)
    val = ValSet(args.task)
    scorer = make_scorer(spec, val.cache)
    HEADS_DIR.mkdir(parents=True, exist_ok=True)
    name, _ = primary_metric(spec)
    for subset in args.subsets or spec.subsets:
        ts = None if args.post_only else TrainSet.load(args.task, subset)
        methods = [] if args.post_only else [m for m in (args.methods or available_methods(ts)) if m not in args.exclude]
        for method in methods:
            if method.startswith("ours_") and not ts.cache.exists(f"up_{method}_{subset_key(subset)}"):
                print(f"skip {method} {subset}: not cached (V3 needs S2)", flush=True)
                continue
            t0 = time.time()
            heads, chip_ids, counts = train_and_evaluate(method, ts, val, scorer, args.seeds, cfg)
            value = write_runs(args.task, subset, method, method_step(method, args.step), args.seeds, chip_ids, counts, scorer,
                               {"head": type(heads).__name__, "epochs": cfg.epochs, "train_windows": len(ts.rows),
                                "val_chips": len(chip_ids), "sampled_pixels": ts.pix.shape[1]})
            if isinstance(heads, LinearHeads):
                torch.save(heads.state(), HEADS_DIR / f"{args.task}_{subset_key(subset)}_{method}.pt")
            print(f"{args.task} {subset:6s} {method:17s} {name}={value:.3f}  ({time.time() - t0:.0f}s)", flush=True)
            del heads
            torch.cuda.empty_cache()
        if not args.no_post:
            state = torch.load(HEADS_DIR / f"{args.task}_{subset_key(subset)}_bilinear.pt")
            heads = LinearHeads(state["weight"].to(DEVICE), state["bias"].to(DEVICE))
            run_reachability(args.task, subset, heads, val, scorer, args.seeds)
            run_filters(args.task, subset, heads, val, scorer, args.seeds)
        del ts
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
