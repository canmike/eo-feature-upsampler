"""Fixed 224x224 windows over chips of any size (decision D3).

Train: ``max(1, round(L/224))`` evenly spaced windows per axis (one centred window for
small chips). Validation: ``ceil(L/224)`` evenly spaced windows per axis, so every pixel is
covered; predictions are averaged where windows overlap (sliding-window inference).
Chips smaller than 224 along an axis are padded first (labels padded with ignore_index).
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import torch

WINDOW = 224
Mode = Literal["train", "val"]


def axis_starts(length: int, mode: Mode, window: int = WINDOW) -> list[int]:
    """Window start offsets along one axis of ``length`` >= ``window`` pixels."""
    if length < window:
        raise ValueError(f"axis of {length} px is shorter than the window; pad first")
    span = length - window
    n = max(1, round(length / window)) if mode == "train" else math.ceil(length / window)
    if n == 1:
        return [span // 2 if mode == "train" else 0] if span else [0]
    return [round(i * span / (n - 1)) for i in range(n)]


def window_grid(height: int, width: int, mode: Mode, window: int = WINDOW) -> list[tuple[int, int]]:
    """All (y0, x0) window origins for a chip, row-major."""
    return [(y, x) for y in axis_starts(height, mode, window) for x in axis_starts(width, mode, window)]


def pad_to_window(array: np.ndarray, fill: float, window: int = WINDOW) -> np.ndarray:
    """Pad the last two axes at the bottom/right up to ``window`` if they are smaller."""
    h, w = array.shape[-2:]
    ph, pw = max(0, window - h), max(0, window - w)
    if not (ph or pw):
        return array
    pad = [(0, 0)] * (array.ndim - 2) + [(0, ph), (0, pw)]
    return np.pad(array, pad, constant_values=fill)


class WindowMerger:
    """Average per-window predictions (C, 224, 224) back into a chip-sized map (C, H, W)."""

    def __init__(self, channels: int, height: int, width: int, device: str | torch.device = "cpu"):
        self.sum = torch.zeros(channels, height, width, device=device)
        self.count = torch.zeros(1, height, width, device=device)

    def add(self, pred: torch.Tensor, y0: int, x0: int) -> None:
        h, w = pred.shape[-2:]
        self.sum[:, y0:y0 + h, x0:x0 + w] += pred
        self.count[:, y0:y0 + h, x0:x0 + w] += 1

    def result(self) -> torch.Tensor:
        if (self.count == 0).any():
            raise RuntimeError("some pixels were not covered by any window")
        return self.sum / self.count
