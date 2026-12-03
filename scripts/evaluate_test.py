"""Steps 2.9-2.12 on the test split (after G1): every method scored once with its validation choices.

  linear heads    the heads saved by the validation runs (no retraining): bilinear, raw-band
                  concatenation, E0 (both files), NAF, Upsample Anything, our frozen run
  filters         step 1.4 heads + the setting chosen on validation (step 1.11 run records)
  conv heads      rawcat_conv: the heads saved by the validation run if there are any (Part 2d, D52)
  retrained       heads that were never saved, trained again with the validation settings and
                  seeds: rawcat_conv before Part 2d, ours_<run>_conv (step 2.12a), ours_<run>_ctrl (step 2.11a)

    python scripts/evaluate_test.py --task mados --methods bilinear ours_A --allow-test
    python scripts/evaluate_test.py --task hlsburnscars --methods bilinear ours_A --split val --dry-run

``--split val --dry-run`` reproduces the validation scores without writing records (a check
that the saved heads and settings load correctly).
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from eoup.data.cache import WindowCache, subset_key
from eoup.data.tasks import TASKS
from eoup.encoders.terramind import RUN_SUFFIX
from eoup.eval.head_runs import (conv_predictor, filter_predictor, linear_predictor, load_conv_heads, load_linear_heads,
                                 primary_metric, train_and_evaluate, write_runs)
from eoup.eval.heads import HeadConfig
from eoup.eval.part1 import FeatureSource, TrainSet, ValSet, evaluate, make_scorer, subset_rows
from eoup.paths import RESULTS_ROOT

FILTERS = ("guided_filter", "jbu")


def retrained(method: str) -> bool:
    return method == "rawcat_conv" or (method.startswith("ours_") and method.endswith(("_conv", "_ctrl")))


def step_of(task: str, method: str, split: str = "test") -> str:
    """Plan step of a record. On validation only the guidance control is written here; it takes the
    step of our validation runs (2b.C), so it does not overwrite its test record (2.11)."""
    if split == "val":
        if not method.endswith("_ctrl"):
            raise ValueError(f"{method}: validation records come from train_heads.py (use --dry-run here)")
        return "2b.C"
    if method.endswith("_ctrl"):
        return "2.11"
    if method.startswith("ours_") and method.endswith("_conv"):
        return "2.12"
    return "2.9" if TASKS[task].kind == "segmentation" else "2.10"


def filter_params(task: str, subset: str, family: str) -> tuple[float, float]:
    rec = json.loads((RESULTS_ROOT / "runs" / f"step_1_11_{family}_{task}_{subset_key(subset)}_s0{RUN_SUFFIX}.json").read_text())
    return rec["config"]["params"]["a"], rec["config"]["params"]["b"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True, choices=list(TASKS))
    p.add_argument("--subsets", nargs="*")
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=80, help="for retrained heads (BioMassters conv heads: 20, D28)")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--allow-test", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="print scores, write no records")
    p.add_argument("--ua-head-first", action="store_true",
                   help="Upsample Anything: upsample head scores instead of features (exact; D56)")
    args = p.parse_args()
    spec = TASKS[args.task]
    data = ValSet(args.task, args.split, allow_test=args.allow_test)
    scorer = make_scorer(spec, WindowCache(args.task, "val"))        # regression bins from validation labels
    name, _ = primary_metric(spec)
    n_s = len(args.seeds)
    for subset in args.subsets or spec.subsets:
        rows = subset_rows(data.windows, subset)
        ts = None
        for method in args.methods:
            t0 = time.time()
            if method.endswith("_ctrl") and subset != "S2":
                continue                                  # step 2.11a control: S2 subset only
            if method in FILTERS:
                heads = load_linear_heads(args.task, subset, "bilinear")
                a, b = filter_params(args.task, subset, method)
                with torch.no_grad():
                    chip_ids, counts = evaluate(data, rows, filter_predictor(method, a, b, heads, data, subset, n_s),
                                                n_s, scorer)
                config = {"heads": "step 1.4 (saved)", "params": {"a": a, "b": b}, "selected_on": "val"}
            elif method == "rawcat_conv" and (conv := load_conv_heads(args.task, subset, method)) is not None:
                with torch.no_grad():
                    chip_ids, counts = evaluate(data, rows, conv_predictor(method, conv, FeatureSource(data, method, subset)),
                                                n_s, scorer)
                config = {"heads": "saved from the validation run"}
            elif retrained(method):
                ts = ts or TrainSet.load(args.task, subset)
                _, chip_ids, counts = train_and_evaluate(method, ts, data, scorer, args.seeds,
                                                         HeadConfig(epochs=args.epochs))
                config = {"heads": "retrained (validation settings and seeds)", "epochs": args.epochs}
            else:
                heads = load_linear_heads(args.task, subset, method)
                if heads is None:
                    print(f"skip {method} {subset}: no saved heads", flush=True)
                    continue
                head_first = args.ua_head_first and method == "ua"
                with torch.no_grad():
                    chip_ids, counts = evaluate(data, rows, linear_predictor(method, heads, FeatureSource(data, method, subset),
                                                                             head_first), n_s, scorer)
                config = {"heads": "saved from the validation run"} | ({"ua_head_first": True} if head_first else {})
            if args.dry_run:
                value = sum(scorer.metrics(counts[i].sum(0))[name] for i in range(n_s)) / n_s
            else:
                value = write_runs(args.task, subset, method, step_of(args.task, method, args.split), args.seeds, chip_ids, counts,
                                   scorer, config | {"split": args.split}, split=args.split)
            print(f"{args.split} {args.task} {subset:6s} {method:17s} {name}={value:.3f}  ({time.time() - t0:.0f}s)",
                  flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
