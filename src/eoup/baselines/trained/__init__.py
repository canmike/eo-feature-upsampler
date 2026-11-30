"""Trained literature upsamplers (plan step 2.7): registry and checkpoint loading.

Methods are imported lazily, so that loading one does not import every external repo.
"""

from __future__ import annotations

import importlib

import torch

from eoup.baselines.trained.base import TrainedUpsampler
from eoup.encoders.terramind import RUN_SUFFIX
from eoup.paths import CHECKPOINT_ROOT

METHODS = {"jafar": "jafar:JAFARUpsampler", "featup": "featup:FeatUpJBU", "uplift": "uplift:UPLiFTUpsampler"}
CHECKPOINTS = CHECKPOINT_ROOT / "part2b"


def method_class(name: str) -> type[TrainedUpsampler]:
    module, cls = METHODS[name].split(":")
    return getattr(importlib.import_module(f"eoup.baselines.trained.{module}"), cls)


def build(name: str, dim: int, train: bool = False) -> TrainedUpsampler:
    return method_class(name)(dim, train=train)


def load_trained(run_id: str, checkpoint: str = "last.pt") -> TrainedUpsampler:
    """A trained run from checkpoints/part2b/<run_id><encoder suffix>/ (TerraMind-base runs end in
    ``_base``, D49), frozen, in eval mode, without its training-only modules."""
    state = torch.load(CHECKPOINTS / f"{run_id}{RUN_SUFFIX}" / checkpoint, map_location="cpu", weights_only=False)
    model = build(state["method"], state["dim"])
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    assert not missing and all(k.startswith(model.TRAIN_ONLY) for k in unexpected), (missing, unexpected)
    return model.eval().requires_grad_(False)


def is_trained_method(method: str) -> bool:
    """Method names of trained literature runs are their run ids: jafar, featup, uplift."""
    return method.removesuffix("_ctrl") in METHODS
