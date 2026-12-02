"""Head runs shared by validation (scripts/train_heads.py) and test (scripts/evaluate_test.py).

A *method* turns window rows into per-seed score maps (S, B, K, H, W):
  linear heads   on bilinear, released-upsampler or our features (+ raw bands: rawcat_linear)
  conv heads     rawcat_conv (bilinear features + raw bands), ours_<run>_conv (our features, step 2.12a)
  filters        step 1.4 heads on every patch, then the guided filter or joint bilateral upsampling
Each run writes one record per seed with per-chip counts (``write_runs``).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from eoup.baselines.filters import guided_filter, joint_bilateral_upsampling
from eoup.data.cache import subset_key
from eoup.data.tasks import TASKS
from eoup.encoders.terramind import ENCODER_NAME, RUN_SUFFIX
from eoup.eval.heads import (GroupedConvHeads, HeadConfig, LinearHeads, train_conv_heads, train_linear_heads,
                             train_linear_heads_full)
from eoup.eval.part1 import DEVICE, FeatureSource, TrainSet, ValSet, evaluate, ours_guidance, raw_channels, subset_rows
from eoup.eval.records import RunRecord
from eoup.paths import CHECKPOINT_ROOT
from eoup.upsamplers.model import load_upsampler
from eoup.upsamplers.released import bilinear

HEADS_DIR = Path(os.environ.get("EOUP_HEADS_DIR", CHECKPOINT_ROOT / "part1_heads"))  # override: smoke tests
Predictor = Callable[[np.ndarray], torch.Tensor]


def primary_metric(spec) -> tuple[str, int]:
    """Metric used to pick settings, and its sign (+1 higher is better)."""
    return ("mIoU", 1) if spec.kind == "segmentation" else ("RMSE", -1)


def feature_method(method: str) -> str:
    """The features a method's head reads: ours_<run>_conv reads ours_<run>."""
    return method.removesuffix("_conv") if method.startswith("ours_") else method


def write_runs(task: str, subset: str, method: str, step: str, seeds: list[int], chip_ids: list[str],
               counts: np.ndarray, scorer, config: dict, split: str = "val") -> float:
    """One run record per seed; returns the seed-mean primary metric."""
    name, _ = primary_metric(TASKS[task])
    values = []
    for i, seed in enumerate(seeds):
        run = RunRecord(run_id=f"step_{step.replace('.', '_')}_{method}_{task}_{subset_key(subset)}_s{seed}{RUN_SUFFIX}",
                        step=step, method=method, encoder=ENCODER_NAME, seed=seed, config=config)
        metrics = scorer.metrics(counts[i].sum(0))
        run.add_metrics(task, split, subset, metrics)
        run.write_per_chip(chip_ids, counts[i], scorer.column_names())
        run.finish()
        values.append(metrics[name])
    return float(np.mean(values))


def heads_path(task: str, subset: str, method: str):
    return HEADS_DIR / f"{task}_{subset_key(subset)}_{method}{RUN_SUFFIX}.pt"


def save_heads(task: str, subset: str, method: str, heads: LinearHeads | GroupedConvHeads) -> None:
    """Save a validation run's heads; test scoring reuses them (D38). Conv heads are saved since
    Part 2d (D52); earlier tasks' conv heads were retrained on test."""
    HEADS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(heads.state() if isinstance(heads, LinearHeads) else {"conv": heads.checkpoint()},
               heads_path(task, subset, method))


def load_conv_heads(task: str, subset: str, method: str) -> GroupedConvHeads | None:
    path = heads_path(task, subset, method)
    if not path.exists():
        return None
    state = torch.load(path)
    return GroupedConvHeads.from_checkpoint(state["conv"]).to(DEVICE) if "conv" in state else None


def load_linear_heads(task: str, subset: str, method: str) -> LinearHeads | None:
    path = heads_path(task, subset, method)
    if not path.exists():
        return None
    state = torch.load(path)
    return LinearHeads(state["weight"].to(DEVICE), state["bias"].to(DEVICE))


def linear_predictor(method: str, heads: LinearHeads, src: FeatureSource, head_first: bool = False) -> Predictor:
    """``head_first`` (Upsample Anything only): apply the heads to the patch features and upsample the
    scores. Exact in arithmetic: UA's output is a normalized weighted average of patch vectors (weights
    from the image and the fitted kernels, summing to 1), so UA(W f + b) = W UA(f) + b. It upsamples
    S*K score channels instead of D = 768 features (Part 2d test, D56)."""
    if method == "rawcat_linear":
        return lambda rows: heads(torch.cat([src(rows), src.raw(rows)], 1))
    if head_first:
        assert method == "ua", method

        def predict(rows):
            scores = heads(src.lowres(rows))                           # (S, B, K, g, g)
            s, b, k = scores.shape[:3]
            up = src.ua_apply(rows, scores.transpose(0, 1).flatten(1, 2))   # (B, S*K, H, W)
            return up.view(b, s, k, *up.shape[-2:]).transpose(0, 1)
        return predict
    return lambda rows: heads(src(rows))


def conv_predictor(method: str, heads, src: FeatureSource) -> Predictor:
    def predict(rows):
        with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
            x = torch.cat([src(rows), src.raw(rows)], 1) if method == "rawcat_conv" else src(rows)
            return heads.shared(x).float()
    return predict


@torch.no_grad()
def ours_full_features(run_id: str, ts: TrainSet, chunk: int = 32) -> torch.Tensor:
    """Our upsampler's full-resolution features of every training window, (N, D, H, W) bf16 on
    the GPU (step 2.12a trains conv heads on them; ~19-28 GB for Sen1Floods11 and MADOS)."""
    model = load_upsampler(run_id).to(DEVICE)
    arrays = {k: ts.cache.load(k) for k in ("s2", "s1", "rgb") if ts.cache.exists(k)}
    out = []
    for i in range(0, len(ts.rows), chunk):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            g = ours_guidance(model.variant, ts.spec, ts.subset, arrays, ts.rows[i:i + chunk])
            out.append(model(g, ts.feats[i:i + chunk].float(), (ts.window, ts.window)).to(torch.bfloat16))
    return torch.cat(out)


def train_and_evaluate(method: str, ts: TrainSet, val: ValSet, scorer, seeds: list[int], cfg: HeadConfig):
    """Train ``method``'s heads on the training windows and score them on ``val`` (any split)."""
    spec, subset = ts.spec, ts.subset
    seg = spec.kind == "segmentation"
    out_dim = spec.num_classes if seg else 1
    full_valid = (ts.labels != spec.ignore_index) if seg else torch.isfinite(ts.labels)
    src = FeatureSource(val, feature_method(method), subset)
    if method == "bilinear_full":
        heads = train_linear_heads_full(ts.feats, ts.labels, full_valid, out_dim, spec.kind, seeds, cfg)
        predict = linear_predictor(method, heads, src)
    elif method == "rawcat_conv":
        raw = ts.raw_all()
        size = (ts.window, ts.window)
        make = lambda idx: torch.cat([bilinear(ts.feats[idx].float(), size), raw[idx].float()], 1)  # noqa: E731
        heads = train_conv_heads(make, ts.labels, full_valid, ts.feats.shape[1] + raw_channels(spec, subset),
                                 out_dim, spec.kind, seeds, cfg)
        del raw
        predict = conv_predictor(method, heads, src)
    elif method.startswith("ours_") and method.endswith("_conv"):
        up = ours_full_features(feature_method(method).removeprefix("ours_"), ts)
        heads = train_conv_heads(lambda idx: up[idx].float(), ts.labels, full_valid, up.shape[1], out_dim,
                                 spec.kind, seeds, cfg)
        del up
        predict = conv_predictor(method, heads, src)
    else:
        y, valid = ts.sampled_labels
        if method in ("bilinear", "rawcat_linear"):
            x = ts.bilinear_sampled()
        elif method == "nearest":
            x = ts.nearest_sampled()
        else:
            x = ts.cached_sampled(method)
        if method == "rawcat_linear":
            x = torch.cat([x, ts.raw_sampled()], -1)
        heads = train_linear_heads(x, y, valid, out_dim, spec.kind, seeds, cfg)
        del x
        predict = linear_predictor(method, heads, src)
    with torch.no_grad():
        chip_ids, counts = evaluate(val, subset_rows(val.windows, subset), predict, len(seeds), scorer)
    return heads, chip_ids, counts


def patch_scores(heads: LinearHeads, val: ValSet, subset: str, rows: np.ndarray, seg: bool) -> torch.Tensor:
    """Step 1.4 heads applied to every patch: (B, S*K, g, g) probabilities (seg) or values."""
    feats = torch.from_numpy(val.feats[subset][rows].astype(np.float32)).to(DEVICE)
    s = heads(feats)                                                 # (S, B, K, g, g)
    if seg:
        s = s.softmax(2)
    return s.transpose(0, 1).flatten(1, 2)


def filter_predictor(family: str, a: float, b: float, heads: LinearHeads, val: ValSet, subset: str,
                     n_seeds: int) -> Predictor:
    """Step 1.11: bilinear patch scores refined by the guided filter (radius a, eps b) or joint
    bilateral upsampling (sigma_spatial a, sigma_range b)."""
    seg = val.spec.kind == "segmentation"
    src = FeatureSource(val, "bilinear", subset)
    win = val.window

    def predict(r):
        scores = patch_scores(heads, val, subset, r, seg)
        guide = src.guidance(r)
        if family == "guided_filter":
            out = guided_filter(bilinear(scores, (win, win)), guide, int(a), b)
        else:
            out = joint_bilateral_upsampling(scores, guide, a, b)
        return out.view(len(r), n_seeds, -1, win, win).transpose(0, 1)
    return predict
