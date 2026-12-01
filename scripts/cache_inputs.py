"""J2 phase A: cut chips into windows and cache inputs, labels, RGB and TerraMind features.

For one task and split: read every chip, cut the D3 windows, store inputs/labels/RGB, compute
TerraMind-tiny last-layer features for every modality subset the task allows, sample the
training pixels (D20) and draw the random-guidance control partner of every window.

    python scripts/cache_inputs.py --task sen1floods11 --split train

``--inputs-from cache/part1`` (D49): the windows, inputs, labels, RGB, control partners, sampled
pixels and Upsample Anything kernels of another encoder's cache are hard-linked (they depend only
on the data and seed 0), and only this encoder's features are computed.

    EOUP_ENCODER=base python scripts/cache_inputs.py --task mados --split val --inputs-from cache/part1
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from eoup.data.cache import SAMPLED_PIXELS, WindowCache, subset_key
from eoup.data.rgb import s2_rgb_uint8
from eoup.data.tasks import TASKS, TaskData
from eoup.data.windows import pad_to_window, window_grid
from eoup.encoders.terramind import ENCODER, PATCH, TerraMindEncoder

SEED = 0
AMP_DTYPE = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


def cut_windows(data: TaskData, split: str, num_workers: int, limit: int | None = None):
    """Yield per-window dicts for all chips (labels padded with ignore_index if needed).

    With ``spec.train_windows_per_chip``, a training chip keeps that many of its D3 windows, drawn
    with a generator seeded by (SEED, chip index), so the choice is the same in every run (D52)."""
    spec = data.spec
    win = spec.window
    loader = DataLoader(range(min(limit or len(data), len(data))), batch_size=None, num_workers=num_workers,
                        collate_fn=lambda i: (i, data[i]))
    mode = "train" if split == "train" else "val"
    label_fill = spec.ignore_index if spec.kind == "segmentation" else np.nan
    for idx, chip in loader:
        label = pad_to_window(chip.label.astype(np.float32), label_fill, win)
        s2 = None if chip.s2 is None else pad_to_window(chip.s2, 0.0, win)
        s1 = None if chip.s1 is None else pad_to_window(chip.s1, 0.0, win)
        h, w = chip.label.shape
        grid = window_grid(*label.shape, mode, win)
        if split == "train" and spec.train_windows_per_chip and len(grid) > spec.train_windows_per_chip:
            pick = np.random.default_rng([SEED, idx]).choice(len(grid), spec.train_windows_per_chip, replace=False)
            grid = [grid[k] for k in sorted(pick)]
        for y, x in grid:
            sl = (slice(y, y + win), slice(x, x + win))
            yield {
                "chip_index": idx, "chip_id": chip.chip_id, "y0": y, "x0": x, "chip_h": h, "chip_w": w,
                "label": label[sl],
                "s2": None if s2 is None else s2[(slice(None), *sl)],
                "s1": None if s1 is None else s1[(slice(None), *sl)],
            }


def sample_pixels(labels: np.ndarray, spec, rng: np.random.Generator, k: int = SAMPLED_PIXELS) -> np.ndarray:
    """(N, H, W) labels -> (N, k) flat indices of valid pixels, -1 padded."""
    out = np.full((len(labels), k), -1, dtype=np.int32)
    for i, lab in enumerate(labels):
        flat = lab.ravel()
        valid = np.flatnonzero(np.isfinite(flat) if spec.kind == "regression" else flat != spec.ignore_index)
        take = rng.choice(valid, size=min(k, len(valid)), replace=False) if len(valid) else valid
        out[i, : len(take)] = np.sort(take)
    return out


def control_partners(chip_index: np.ndarray, has_s2: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """For each window, a random window from a different chip that has S2 (for its RGB); -1 for
    every window of a task without S2 (Kuro Siwo)."""
    candidates = np.flatnonzero(has_s2)
    partner = np.full(len(chip_index), -1, dtype=np.int64)
    for i in range(len(chip_index) if len(candidates) else 0):
        for _ in range(100):
            j = rng.choice(candidates)
            if chip_index[j] != chip_index[i]:
                partner[i] = j
                break
    return partner


@torch.no_grad()
def encode(encoder: TerraMindEncoder, spec, s2: np.ndarray | None, s1: np.ndarray | None,
           has_s2: np.ndarray, subset: str, batch: int = 64) -> np.ndarray:
    """TerraMind last-layer features (EOUP_ENCODER) for one modality subset, (N, D, g, g) float16
    with g = window / 16 (14 for 224 px windows).

    Windows without S2 get S1-only features in S1+S2 and zeros in S2 (excluded there, D16).
    """
    n = len(has_s2)
    g = spec.window // PATCH
    out = np.zeros((n, encoder.embed_dim, g, g), dtype=np.float16)
    for i in range(0, n, batch):
        sl = slice(i, min(i + batch, n))
        groups = {}  # windows with and without S2 need different input dicts
        for with_s2 in (True, False):
            rows = np.flatnonzero(has_s2[sl] == with_s2) + i
            if len(rows) == 0 or (subset == "S2" and not with_s2):
                continue
            inputs = {}
            if "S2" in subset and with_s2:
                inputs[spec.s2_modality] = (torch.from_numpy(s2[rows].astype(np.float32)).cuda(), spec.s2_bands)
            if "S1" in subset:
                inputs[spec.s1_modality] = (torch.from_numpy(s1[rows].astype(np.float32)).cuda(), ("VV", "VH"))
            groups[tuple(rows)] = inputs
        for rows, inputs in groups.items():
            with torch.autocast("cuda", dtype=AMP_DTYPE):
                feats = encoder(inputs)[0]
            out[list(rows)] = feats.float().cpu().numpy().astype(np.float16)
    return out


ENCODER_FREE = ("windows.parquet", "labels.npy", "s2.npy", "s1.npy", "rgb.npy", "ctrl_index.npy", "pix_idx.npy")


def link_inputs(src: WindowCache, dst: WindowCache) -> None:
    """Hard-link every encoder-independent file of ``src`` into ``dst`` (no extra space or inodes)."""
    dst.dir.mkdir(parents=True, exist_ok=True)
    names = [n for n in ENCODER_FREE if (src.dir / n).exists()] + [f.name for f in src.dir.glob("ua_params_shard*.npy")]
    for name in names:
        if not (dst.dir / name).exists():
            os.link(src.dir / name, dst.dir / name)
    print(f"linked {len(names)} files from {src.dir}", flush=True)


def encode_all(cache: WindowCache, spec, s2, s1, has_s2: np.ndarray, t0: float) -> None:
    encoder = TerraMindEncoder(ENCODER, modalities=tuple(m for m in (spec.s2_modality, spec.s1_modality) if m)).cuda()
    for subset in spec.subsets:
        cache.save(f"feats_{subset_key(subset)}", encode(encoder, spec, s2, s1, has_s2, subset))
        print(f"  features {subset} done ({time.time() - t0:.0f}s)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True, choices=list(TASKS))
    p.add_argument("--split", required=True, choices=["train", "val", "test"])
    p.add_argument("--allow-test", action="store_true", help="unlock the test split (G2/G3 only)")
    p.add_argument("--num-workers", type=int, default=14)
    p.add_argument("--limit", type=int, help="first N chips only (smoke tests)")
    p.add_argument("--inputs-from", type=Path, help="cache root whose encoder-independent files are hard-linked")
    args = p.parse_args()
    t0 = time.time()
    spec = TASKS[args.task]
    cache = WindowCache(args.task, args.split)
    rng = np.random.default_rng(SEED)
    if args.inputs_from is not None:
        if args.split == "test" and not args.allow_test:
            raise PermissionError("Test split is locked before G2/G3 (pass --allow-test).")
        link_inputs(WindowCache(args.task, args.split, root=args.inputs_from), cache)
        s2 = cache.load("s2") if cache.exists("s2") else None
        s1 = cache.load("s1") if cache.exists("s1") else None
        encode_all(cache, spec, s2, s1, cache.windows.has_s2.to_numpy(), t0)
        print(f"{args.task}/{args.split} features cached in {time.time() - t0:.0f}s -> {cache.dir}", flush=True)
        return

    rows, labels, s2s, s1s = [], [], [], []
    data = TaskData(args.task, args.split, allow_test=args.allow_test)
    for win in cut_windows(data, args.split, args.num_workers, args.limit):
        labels.append(win.pop("label"))
        s2s.append(win.pop("s2"))
        s1s.append(win.pop("s1"))
        rows.append(win)
    df = pd.DataFrame(rows)
    df.insert(0, "window_id", np.arange(len(df)))
    df["has_s2"] = [s is not None for s in s2s]
    df["has_s1"] = [s is not None for s in s1s]
    print(f"{args.task}/{args.split}: {df.chip_index.nunique()} chips -> {len(df)} windows "
          f"({(~df.has_s2).sum()} without S2) in {time.time() - t0:.0f}s", flush=True)

    labels = np.stack(labels)
    cache.save("labels", labels.astype(np.float32 if spec.kind == "regression" else np.int16))
    s2 = s1 = None
    if spec.s2_modality:
        zero = np.zeros((len(spec.s2_bands), spec.window, spec.window), np.float16)
        s2 = np.stack([zero if s is None else s.astype(np.float16) for s in s2s])
        cache.save("s2", s2)
        cache.save("rgb", np.stack([s2_rgb_uint8(x.astype(np.float32), spec.s2_bands) for x in s2]))
    if spec.s1_modality:
        s1 = np.stack([np.zeros((2, spec.window, spec.window), np.float16) if s is None else s.astype(np.float16)
                       for s in s1s])
        cache.save("s1", s1)
    del s2s, s1s

    has_s2 = df.has_s2.to_numpy()
    encode_all(cache, spec, s2, s1, has_s2, t0)

    cache.save("ctrl_index", control_partners(df.chip_index.to_numpy(), has_s2, rng))
    if args.split == "train":
        cache.save("pix_idx", sample_pixels(labels, spec, rng))
    cache.save_windows(df)
    print(f"{args.task}/{args.split} cached in {time.time() - t0:.0f}s -> {cache.dir}", flush=True)


if __name__ == "__main__":
    main()
