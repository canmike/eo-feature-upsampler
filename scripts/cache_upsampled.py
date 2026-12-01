"""J2 phase B: released upsamplers on the cached windows (steps 1.10, 1.13; decision D20).

  --method anyup_paper | anyup_multi | naf        train split: upsampled features at the
                                                  sampled pixels, for every subset with S2
  --method anyup_paper_ctrl | anyup_multi_ctrl    same, guidance = RGB of another chip (S2 only)
  --method jafar | featup | uplift                 trained literature upsamplers (step 2.7), same
  --method ua_fit --shard k --num-shards n        Upsample Anything kernels for train+val
                                                  windows, one file per shard
  --method ua                                     train split: UA features at sampled pixels
  --method ours_<run_id>                          our trained upsampler (Part 2), every subset
                                                  it supports (V3: subsets with S2)
  --method ours_<run_id>_ctrl                     same, guidance of another chip (S2 subset, step 2.11a)

    python scripts/cache_upsampled.py --task mados --method anyup_paper
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from eoup.baselines.trained import is_trained_method, load_trained
from eoup.data.cache import WindowCache, subset_key
from eoup.data.rgb import imagenet_normalize
from eoup.data.tasks import TASKS
from eoup.eval.part1 import ours_guidance, ours_subsets, subset_rows
from eoup.upsamplers.model import load_upsampler
from eoup.upsamplers.released import AnyUpUpsampler, NAFUpsampler, UpsampleAnything

GUIDED_SUBSETS = ("S2", "S1+S2")  # released upsamplers need S2 RGB guidance


def gather_pixels(up: torch.Tensor, pix: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W) upsampled features, (B, K) flat indices (-1 = none) -> (B, K, C)."""
    flat = up.flatten(2)
    idx = pix.clamp(min=0).long()
    out = torch.gather(flat, 2, idx[:, None, :].expand(-1, flat.shape[1], -1)).transpose(1, 2)
    return out * (pix >= 0)[..., None]


def run_guided(task: str, method: str, batch: int) -> None:
    spec = TASKS[task]
    cache = WindowCache(task, "train")
    df = cache.windows
    rows = np.flatnonzero(df.has_s2.to_numpy())
    rgb, pix = cache.load("rgb"), cache.load("pix_idx")
    control = method.endswith("_ctrl")
    partner = cache.load("ctrl_index") if control else None
    subsets = ["S2"] if control else [s for s in spec.subsets if s in GUIDED_SUBSETS]
    base = method.removesuffix("_ctrl")
    if base.startswith("anyup"):
        model = AnyUpUpsampler(base.split("_")[1]).cuda()
    elif base == "naf":
        model = NAFUpsampler().cuda()
    elif is_trained_method(base):
        model = load_trained(base).cuda()
    else:
        ua = UpsampleAnything()
        params = cache.ua_params()
    for subset in subsets:
        feats = cache.load(f"feats_{subset_key(subset)}")
        out = cache.create(f"up_{method}_{subset_key(subset)}", (len(df), pix.shape[1], feats.shape[1]), np.float16)
        for i in range(0, len(rows), batch):
            r = rows[i:i + batch]
            g = partner[r] if control else r
            f = torch.from_numpy(feats[r].astype(np.float32)).cuda()
            img = torch.from_numpy(np.asarray(rgb[g])).cuda()
            if base == "ua":
                up = torch.cat([ua.apply(torch.from_numpy(params[j]).cuda(), img[k:k + 1].float() / 255, f[k:k + 1])
                                for k, j in enumerate(r)])
            else:
                up = model(imagenet_normalize(img), f)
            out[r] = gather_pixels(up, torch.from_numpy(np.asarray(pix[r])).cuda()).cpu().numpy().astype(np.float16)
        out.flush()
        print(f"{task} {method} {subset}: {len(rows)} windows", flush=True)


@torch.no_grad()
def run_ours(task: str, method: str, batch: int) -> None:
    spec = TASKS[task]
    cache = WindowCache(task, "train")
    df, pix = cache.windows, cache.load("pix_idx")
    control = method.endswith("_ctrl")
    partner = cache.load("ctrl_index") if control else None
    model = load_upsampler(method.removesuffix("_ctrl").removeprefix("ours_")).cuda()
    arrays = {k: cache.load(k) for k in ("s2", "s1", "rgb") if cache.exists(k)}
    for subset in (["S2"] if control else ours_subsets(model.variant, spec)):
        rows = subset_rows(df, subset)
        feats = cache.load(f"feats_{subset_key(subset)}")
        out = cache.create(f"up_{method}_{subset_key(subset)}", (len(df), pix.shape[1], feats.shape[1]), np.float16)
        for i in range(0, len(rows), batch):
            r = rows[i:i + batch]
            g = partner[r] if control else r
            f = torch.from_numpy(feats[r].astype(np.float32)).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                up = model(ours_guidance(model.variant, spec, subset, arrays, g), f, (spec.window, spec.window)).float()
            out[r] = gather_pixels(up, torch.from_numpy(np.asarray(pix[r])).cuda()).cpu().numpy().astype(np.float16)
        out.flush()
        print(f"{task} {method} {subset}: {len(rows)} windows", flush=True)


def run_ua_fit(task: str, shard: int, num_shards: int, splits: list[str]) -> None:
    ua = UpsampleAnything()
    for split in splits:
        cache = WindowCache(task, split)
        rows = np.array_split(np.flatnonzero(cache.windows.has_s2.to_numpy()), num_shards)[shard]
        rgb, g = cache.load("rgb"), (cache.grid, cache.grid)
        params = np.stack([ua.fit(torch.from_numpy(np.asarray(rgb[r])).cuda()[None].float() / 255, g).cpu().numpy()
                           for r in rows]) if len(rows) else np.zeros((0, 4, *g), np.float32)
        np.save(cache.path(f"ua_params_shard{shard:02d}of{num_shards:02d}"), {"rows": rows, "params": params})
        print(f"{task}/{split} UA shard {shard}/{num_shards}: {len(rows)} windows", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True, choices=list(TASKS))
    p.add_argument("--method", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--splits", nargs="+", default=["train", "val"], help="ua_fit: splits to fit")
    p.add_argument("--allow-test", action="store_true", help="unlock the test split (G2/G3 only)")
    args = p.parse_args()
    t0 = time.time()
    if args.method == "ua_fit":
        if "test" in args.splits and not args.allow_test:
            raise PermissionError("Test split is locked before G2/G3 (pass --allow-test).")
        run_ua_fit(args.task, args.shard, args.num_shards, args.splits)
    elif args.method.startswith("ours_"):
        run_ours(args.task, args.method, args.batch)
    else:
        run_guided(args.task, args.method, args.batch)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
