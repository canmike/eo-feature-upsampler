"""Score PANGAEA decoders with our scorer on our windows (Part 2c, D49).

PANGAEA's evaluator reports mIoU/RMSE only, on its own tiling. Here the best checkpoint of each
seed's run (selected on validation by PANGAEA) is evaluated on the cached windows, with overlap
averaging, and written as per-chip counts. So decoders get boundary F1 and pair with the
linear-head methods in the bootstrap (same chips, windows and merging). The seeds are evaluated
jointly, like the seeds of a linear head.

    EOUP_ENCODER=base python scripts/score_decoders.py --task mados --subset S2 --decoder upernet_ours
    EOUP_ENCODER=base python scripts/score_decoders.py --task mados --subset S2 --decoder upernet --split test --allow-test
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from eoup.data.cache import WindowCache
from eoup.data.tasks import TASKS
from eoup.data.windows import WINDOW
from eoup.encoders.terramind import ENCODER_NAME
from eoup.eval.head_runs import primary_metric, write_runs
from eoup.eval.pangaea_runs import best_experiment, run_dir
from eoup.eval.part1 import DEVICE, ValSet, evaluate, make_scorer, subset_rows


def load_decoder(exp_dir) -> torch.nn.Module:
    """Encoder + decoder of a PANGAEA experiment, with its best checkpoint, in eval mode."""
    cfg = OmegaConf.load(exp_dir / "configs" / "config.yaml")
    decoder = instantiate(cfg.decoder, encoder=instantiate(cfg.encoder))
    ckpt = next(exp_dir.glob("*_best.pth"))
    decoder.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["model"])
    return decoder.to(DEVICE).eval()


def predictor(models: list[torch.nn.Module], data: ValSet, subset: str):
    """Window rows -> (S, B, K, H, W) decoder outputs; inputs in PANGAEA's raw units, T = 1."""
    spec = data.spec

    def predict(rows: np.ndarray) -> torch.Tensor:
        img = {}
        if "S2" in subset:
            s2 = torch.from_numpy(data.arrays["s2"][rows].astype(np.float32)).to(DEVICE)
            img["optical"] = (s2 / spec.s2_scale)[:, :, None]
        if "S1" in subset:
            img["sar"] = torch.from_numpy(data.arrays["s1"][rows].astype(np.float32)).to(DEVICE)[:, :, None]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return torch.stack([m(img, output_shape=(WINDOW, WINDOW)).float() for m in models])
    return predict


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True, choices=list(TASKS))
    p.add_argument("--subset", required=True)
    p.add_argument("--decoder", required=True, choices=["upernet", "upernet_raw", "upernet_ours"])
    p.add_argument("--trained-step", default="2.12")
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--allow-test", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="print scores, write no records")
    args = p.parse_args()
    t0 = time.time()
    spec = TASKS[args.task]
    data = ValSet(args.task, args.split, allow_test=args.allow_test)
    scorer = make_scorer(spec, WindowCache(args.task, "val"))        # regression bins from validation labels
    exps = [best_experiment(run_dir(args.trained_step, ENCODER_NAME, args.decoder, args.task, args.subset, s))
            for s in args.seeds]
    models = [load_decoder(e) for e in exps]
    chip_ids, counts = evaluate(data, subset_rows(data.windows, args.subset), predictor(models, data, args.subset),
                                len(models), scorer)
    name, _ = primary_metric(spec)
    if args.dry_run:
        value = float(np.mean([scorer.metrics(counts[i].sum(0))[name] for i in range(len(models))]))
    else:
        step = args.trained_step if args.split == "val" else ("2.9" if spec.kind == "segmentation" else "2.10")
        value = write_runs(args.task, args.subset, args.decoder, step, args.seeds, chip_ids, counts, scorer,
                           {"experiments": [str(e) for e in exps], "split": args.split, "scorer": "eoup windows (D49)"},
                           split=args.split)
    print(f"{args.split} {args.task} {args.subset:6s} {args.decoder:13s} {name}={value:.3f}  ({time.time() - t0:.0f}s)",
          flush=True)


if __name__ == "__main__":
    main()
