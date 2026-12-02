"""Part 1 head evaluation on the cached windows (steps 1.4, 1.8, 1.10-1.13; D3, D16, D20).

``TrainSet`` holds one task/subset's training data on the GPU (features at sampled pixels or
full windows). ``ValSet`` streams validation windows chip by chip; a ``Predictor`` turns a batch
of windows into per-seed score maps, which are merged per chip (overlap averaging) and scored
into per-chip count vectors for the bootstrap.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np
import torch
import torch.nn.functional as F

from eoup.data.cache import WindowCache, subset_key
from eoup.baselines.trained import is_trained_method, load_trained
from eoup.data.rgb import imagenet_normalize, s1_guidance
from eoup.data.tasks import TASKS, TaskSpec
from eoup.data.windows import WindowMerger
from eoup.encoders.terramind import PATCH, TM_BANDS, standardize
from eoup.eval.metrics import RegScorer, SegScorer
from eoup.upsamplers.model import load_upsampler, pack_guidance
from eoup.upsamplers.released import AnyUpUpsampler, NAFUpsampler, UpsampleAnything, bilinear, nearest

DEVICE = os.environ.get("EOUP_DEVICE", "cuda")   # "cpu" for small figure scripts on the login node


def subset_rows(windows, subset: str) -> np.ndarray:
    """Windows that have every modality of the subset (D16)."""
    ok = np.ones(len(windows), bool)
    if "S2" in subset:
        ok &= windows.has_s2.to_numpy()
    if "S1" in subset:
        ok &= windows.has_s1.to_numpy()
    return np.flatnonzero(ok)


def raw_bands(spec: TaskSpec, subset: str, s2: torch.Tensor | None, s1: torch.Tensor | None) -> torch.Tensor:
    """Standardized raw input bands of a subset (available bands only), (B, C_raw, H, W)."""
    parts = []
    if "S2" in subset:
        std = standardize(s2.float(), spec.s2_modality, spec.s2_bands)
        parts.append(std[:, [TM_BANDS[spec.s2_modality].index(b) for b in spec.s2_bands]])
    if "S1" in subset:
        parts.append(standardize(s1.float(), spec.s1_modality, ("VV", "VH")))
    return torch.cat(parts, 1)


def raw_channels(spec: TaskSpec, subset: str) -> int:
    return ("S2" in subset) * len(spec.s2_bands) + ("S1" in subset) * 2


def make_scorer(spec: TaskSpec, val_cache: WindowCache):
    if spec.kind == "segmentation":
        return SegScorer(spec.num_classes, spec.ignore_index, spec.main_class)
    labels = val_cache.load("labels")
    return RegScorer(RegScorer.quantile_edges(np.asarray(labels[::4]).ravel()))


@dataclass
class TrainSet:
    """Training windows of one task and subset, on the GPU."""

    spec: TaskSpec
    subset: str
    rows: np.ndarray
    feats: torch.Tensor        # (N, D, g, g) float16, g = window / 16
    labels: torch.Tensor       # (N, window, window)
    pix: torch.Tensor          # (N, K) int64, -1 = none
    cache: WindowCache

    @classmethod
    def load(cls, task: str, subset: str) -> "TrainSet":
        spec = TASKS[task]
        cache = WindowCache(task, "train")
        rows = subset_rows(cache.windows, subset)
        feats = torch.from_numpy(np.asarray(cache.load(f"feats_{subset_key(subset)}")[rows])).to(DEVICE)
        labels = torch.from_numpy(np.asarray(cache.load("labels")[rows])).to(DEVICE)
        pix = torch.from_numpy(np.asarray(cache.load("pix_idx")[rows]).astype(np.int64)).to(DEVICE)
        return cls(spec, subset, rows, feats, labels, pix, cache)

    @property
    def sampled_labels(self) -> tuple[torch.Tensor, torch.Tensor]:
        y = self.labels.flatten(1).gather(1, self.pix.clamp(min=0))
        return y, self.pix >= 0

    def sampled(self, up: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) maps of these rows' windows -> (B, K, C) at the sampled pixels."""
        flat = up.flatten(2)
        return torch.gather(flat, 2, self.pix.clamp(min=0)[:, None, :].expand(-1, flat.shape[1], -1)).transpose(1, 2)

    @property
    def window(self) -> int:
        return self.spec.window

    def bilinear_sampled(self, chunk: int = 64) -> torch.Tensor:
        out = []
        for i in range(0, len(self.rows), chunk):
            up = bilinear(self.feats[i:i + chunk].float(), (self.window, self.window))
            flat = up.flatten(2)
            p = self.pix[i:i + chunk].clamp(min=0)
            out.append(torch.gather(flat, 2, p[:, None, :].expand(-1, flat.shape[1], -1)).transpose(1, 2).half())
        return torch.cat(out)

    def nearest_sampled(self, chunk: int = 64) -> torch.Tensor:
        """Features at the sampled pixels without upsampling: each pixel's own patch vector."""
        win = self.window
        grid = win // PATCH
        out = []
        for i in range(0, len(self.rows), chunk):
            p = self.pix[i:i + chunk].clamp(min=0)
            patch = (p // win // PATCH) * grid + (p % win) // PATCH
            flat = self.feats[i:i + chunk].flatten(2)
            out.append(torch.gather(flat, 2, patch[:, None, :].expand(-1, flat.shape[1], -1)).transpose(1, 2).half())
        return torch.cat(out)

    def cached_sampled(self, method: str) -> torch.Tensor:
        return torch.from_numpy(np.asarray(self.cache.load(f"up_{method}_{subset_key(self.subset)}")[self.rows])).to(DEVICE)

    def raw_all(self, chunk: int = 256) -> torch.Tensor:
        """Standardized raw bands of all rows, (N, C_raw, H, W) float16 on the GPU."""
        n = len(self.rows)
        return torch.cat([self.raw(torch.arange(i, min(i + chunk, n))).half() for i in range(0, n, chunk)])

    def raw_sampled(self, chunk: int = 256) -> torch.Tensor:
        """Standardized raw bands at the sampled pixels, (N, K, C_raw) float16."""
        out = []
        for i in range(0, len(self.rows), chunk):
            idx = torch.arange(i, min(i + chunk, len(self.rows)))
            flat = self.raw(idx).flatten(2)
            p = self.pix[idx.to(DEVICE)].clamp(min=0)
            out.append(torch.gather(flat, 2, p[:, None, :].expand(-1, flat.shape[1], -1)).transpose(1, 2).half())
        return torch.cat(out)

    def raw(self, idx: torch.Tensor) -> torch.Tensor:
        """Standardized raw bands of rows ``idx`` (positions within this set), full windows."""
        r = self.rows[idx.cpu().numpy()]
        s2 = torch.from_numpy(np.asarray(self.cache.load("s2")[r])).to(DEVICE) if "S2" in self.subset else None
        s1 = torch.from_numpy(np.asarray(self.cache.load("s1")[r])).to(DEVICE) if "S1" in self.subset else None
        return raw_bands(self.spec, self.subset, s2, s1)


class ValSet:
    """Evaluation windows (validation, or test once unlocked) of one task, loaded into host
    memory and served chip by chip."""

    def __init__(self, task: str, split: str = "val", allow_test: bool = False):
        if split == "test" and not allow_test:
            raise PermissionError("Test split is locked before G2/G3 (pass allow_test=True).")
        self.spec = TASKS[task]
        self.split = split
        self.cache = WindowCache(task, split)
        self.windows = self.cache.windows
        self.arrays = {k: np.asarray(self.cache.load(k)) for k in ("labels", "rgb", "s2", "s1", "ctrl_index")
                       if self.cache.exists(k)}
        self.feats = {s: np.asarray(self.cache.load(f"feats_{subset_key(s)}")) for s in self.spec.subsets}
        self._ua = None

    def ua_params(self) -> np.ndarray:
        if self._ua is None:
            self._ua = self.cache.ua_params()
        return self._ua

    def chips(self, rows: np.ndarray) -> Iterator[tuple[str, np.ndarray]]:
        """(chip_id, window rows) for chips whose windows are all in ``rows``."""
        sub = self.windows.iloc[rows]
        for chip_id, g in sub.groupby("chip_index", sort=True):
            yield g.chip_id.iloc[0], g.window_id.to_numpy()

    @property
    def window(self) -> int:
        return self.spec.window

    def chip_shape(self, wins: np.ndarray) -> tuple[int, int]:
        """Size of a chip's merged map: the chip, or the window if the chip was padded."""
        w = self.windows.iloc[wins]
        return max(self.window, int(w.chip_h.iloc[0])), max(self.window, int(w.chip_w.iloc[0]))

    def chip_label(self, wins: np.ndarray) -> torch.Tensor:
        w = self.windows.iloc[wins]
        h, ww = self.chip_shape(wins)
        fill = self.spec.ignore_index if self.spec.kind == "segmentation" else 0
        out = np.full((h, ww), fill, dtype=self.arrays["labels"].dtype)
        win = self.window
        for k, y, x in zip(wins, w.y0, w.x0):
            out[y:y + win, x:x + win] = self.arrays["labels"][k]
        return torch.from_numpy(out).to(DEVICE)


def ours_guidance(variant: str, spec: TaskSpec, subset: str, arrays, rows: np.ndarray) -> torch.Tensor:
    """Guidance for our upsampler from cached windows: V1 packs the subset's S2/S1 bands
    (physical units, the dataset's own band names); V3 uses the step 1.9 RGB image."""
    if variant == "V3":
        return imagenet_normalize(torch.from_numpy(np.asarray(arrays["rgb"][rows])).to(DEVICE))
    s2 = torch.from_numpy(np.asarray(arrays["s2"][rows]).astype(np.float32)).to(DEVICE) if "S2" in subset else None
    s1 = torch.from_numpy(np.asarray(arrays["s1"][rows]).astype(np.float32)).to(DEVICE) if "S1" in subset else None
    return pack_guidance(s2, spec.s2_modality, spec.s2_bands, s1)


def ours_subsets(variant: str, spec: TaskSpec) -> list[str]:
    """V3 needs S2 (RGB guidance); V1 works on every subset."""
    return [s for s in spec.subsets if variant == "V1" or "S2" in s]


Predictor = Callable[[np.ndarray], torch.Tensor]  # window rows -> (S, B, K, H, W) per-seed maps


def evaluate(val: ValSet, rows: np.ndarray, predict: Predictor, n_seeds: int, scorer, batch: int = 16
             ) -> tuple[list[str], np.ndarray]:
    """Merge per-window predictions per chip and score. Returns chip ids, counts (S, chips, D)."""
    spec = val.spec
    chip_ids, counts = [], []
    for chip_id, wins in val.chips(rows):
        w = val.windows.iloc[wins]
        h, ww = val.chip_shape(wins)
        merger = None
        for i in range(0, len(wins), batch):
            b = wins[i:i + batch]
            maps = predict(b).float()                                  # (S, B, K, H, W)
            if merger is None:
                merger = WindowMerger(maps.shape[0] * maps.shape[2], h, ww, device=DEVICE)
            for j, (y, x) in enumerate(zip(w.y0.iloc[i:i + batch], w.x0.iloc[i:i + batch])):
                merger.add(maps[:, j].flatten(0, 1), int(y), int(x))
        merged = merger.result().view(n_seeds, -1, h, ww)
        label = val.chip_label(wins)
        per_seed = []
        for s in range(n_seeds):
            if spec.kind == "segmentation":
                per_seed.append(scorer.counts(merged[s].argmax(0), label))
            else:
                per_seed.append(scorer.counts(merged[s, 0], label.float()))
        chip_ids.append(chip_id)
        counts.append(np.stack(per_seed))
    return chip_ids, np.stack(counts, axis=1)


class FeatureSource:
    """Full-resolution evaluation features (B, D, window, window) for a method and subset."""

    def __init__(self, val: ValSet, method: str, subset: str):
        self.val, self.method, self.subset = val, method, subset
        base = method.removesuffix("_ctrl")
        self.model = None
        if base.startswith("anyup"):
            self.model = AnyUpUpsampler(base.split("_")[1]).to(DEVICE)
        elif base == "naf":
            self.model = NAFUpsampler().to(DEVICE)
        elif base == "ua":
            self.ua = UpsampleAnything()
            self.params = val.ua_params()
        elif base.startswith("ours_"):
            self.model = load_upsampler(base.removeprefix("ours_")).to(DEVICE)
        elif is_trained_method(base):
            self.model = load_trained(base).to(DEVICE)

    def __call__(self, rows: np.ndarray) -> torch.Tensor:
        feats = torch.from_numpy(self.val.feats[self.subset][rows].astype(np.float32)).to(DEVICE)
        size = (self.val.window, self.val.window)
        if self.method in ("bilinear", "bilinear_full", "rawcat_linear", "rawcat_conv"):
            return bilinear(feats, size)
        if self.method == "nearest":
            return nearest(feats, size)
        g = self.val.arrays["ctrl_index"][rows] if self.method.endswith("_ctrl") else rows
        if self.method.startswith("ours_"):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                g_ = ours_guidance(self.model.variant, self.val.spec, self.subset, self.val.arrays, g)
                return self.model(g_, feats, size).float()
        rgb = torch.from_numpy(self.val.arrays["rgb"][g]).to(DEVICE)
        if is_trained_method(self.method):          # 4 windows per call: UPLiFT at 768-d needs ~5 GB per window
            return torch.cat([self.model(imagenet_normalize(rgb[i:i + 4]), feats[i:i + 4]) for i in range(0, len(rows), 4)])
        if self.model is not None:
            return self.model(imagenet_normalize(rgb), feats)
        return torch.cat([self.ua.apply(torch.from_numpy(self.params[r]).to(DEVICE), rgb[k:k + 1].float() / 255,
                                        feats[k:k + 1]) for k, r in enumerate(rows)])

    def lowres(self, rows: np.ndarray) -> torch.Tensor:
        """The cached patch features of ``rows``, (B, D, g, g) float32."""
        return torch.from_numpy(self.val.feats[self.subset][rows].astype(np.float32)).to(DEVICE)

    def ua_apply(self, rows: np.ndarray, x: torch.Tensor) -> torch.Tensor:
        """Upsample Anything with each window's fitted kernels applied to any (B, C, g, g) map."""
        rgb = torch.from_numpy(self.val.arrays["rgb"][rows]).to(DEVICE)
        return torch.cat([self.ua.apply(torch.from_numpy(self.params[r]).to(DEVICE), rgb[k:k + 1].float() / 255,
                                        x[k:k + 1]) for k, r in enumerate(rows)])

    def raw(self, rows: np.ndarray) -> torch.Tensor:
        a = self.val.arrays
        s2 = torch.from_numpy(a["s2"][rows]).to(DEVICE) if "S2" in self.subset else None
        s1 = torch.from_numpy(a["s1"][rows]).to(DEVICE) if "S1" in self.subset else None
        return raw_bands(self.val.spec, self.subset, s2, s1)

    def guidance(self, rows: np.ndarray) -> torch.Tensor:
        """Guidance for the classical filters: RGB in [0, 1], or S1 VV/VH when only S1 is present."""
        if "S2" in self.subset:
            return torch.from_numpy(self.val.arrays["rgb"][rows]).to(DEVICE).float() / 255
        return torch.from_numpy(s1_guidance(self.val.arrays["s1"][rows].astype(np.float32))).to(DEVICE)


def anyup_window_mask(window: int = 224, ratio: float = 0.1) -> torch.Tensor:
    """(window^2, g^2) bool: patches inside AnyUp's attention window of each pixel (step 1.8)."""
    from anyup.layers.attention.attention_masking import compute_attention_mask
    g = window // PATCH
    return ~compute_attention_mask(window, window, g, g, ratio).to(DEVICE)
