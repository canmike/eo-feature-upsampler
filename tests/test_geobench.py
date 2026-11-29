"""GEO-Bench loaders (Part 2b, D42): bands, units, label remapping. Needs data/geobench."""

import numpy as np
import pytest

from eoup.data.geobench import GEOBENCH_ROOT
from eoup.data.tasks import TASKS, TaskData

pytestmark = pytest.mark.skipif(not GEOBENCH_ROOT.exists(), reason="GEO-Bench not downloaded")


@pytest.mark.parametrize("task,n_train", [("cashew", 1350), ("sacrop", 3000)])
def test_chip(task, n_train):
    data = TaskData(task, "train")
    assert len(data) == n_train
    chip = data[0]
    spec = TASKS[task]
    assert chip.s2.shape == (len(spec.s2_bands), 256, 256) and chip.s1 is None
    assert 0 < np.median(chip.s2[spec.s2_bands.index("B4")]) < 5000          # reflectance x 1e4
    assert chip.label.min() >= -1 and chip.label.max() < spec.num_classes


def test_no_data_is_ignored():
    from eoup.data.geobench import GeoBenchSplit
    raw = GeoBenchSplit("m-SA-crop-type", "train", TASKS["sacrop"].s2_bands)
    s2, label = raw.raw(0)
    _, ours = raw[0]
    assert ((label == 0) == (ours == -1)).all() and (ours[label > 0] == label[label > 0] - 1).all()


def test_test_split_locked():
    with pytest.raises(PermissionError):
        TaskData("cashew", "test")


def test_dataloader_workers():
    """Forked workers read the zip concurrently (each must open its own handle)."""
    from torch.utils.data import DataLoader
    data = TaskData("cashew", "train")
    data[0]                                              # parent opens its handle first, as cache_inputs does
    loader = DataLoader(range(32), batch_size=None, num_workers=4, collate_fn=lambda i: data[i].label.shape)
    assert all(shape == (256, 256) for shape in loader)
