"""Part 2d (D52/D53): GEO-Bench-2 reader (tortilla container, units, labels, date rules), the
per-task window size and the saved conv heads."""

import io
import struct

import numpy as np
import pandas as pd
import pytest
import torch

from eoup.data.geobench2 import IGNORE, fotw_window, pastis_date, remap, to_db
from eoup.data.tasks import TASKS
from eoup.data.tortilla import TortillaFile
from eoup.data.windows import window_grid
from eoup.eval.heads import GroupedConvHeads


def _tortilla(items: dict[str, bytes], meta: dict | None = None) -> bytes:
    """A tortilla container holding ``items`` (offsets relative to its start)."""
    body, rows, pos = b"", [], 200
    for name, data in items.items():
        rows.append({"tortilla:id": name, "tortilla:offset": pos, "tortilla:length": len(data)} | (meta or {}))
        body += data
        pos += len(data)
    buf = io.BytesIO()
    pd.DataFrame(rows).to_parquet(buf)
    footer = buf.getvalue()
    head = b"#y" + struct.pack("<QQ", 200 + len(body), len(footer))
    return head + b"\0" * (200 - len(head)) + body + footer


def test_tortilla_nested_samples(tmp_path):
    samples = [_tortilla({"a": b"hello", "b": b"world!"}), _tortilla({"a": b"x" * 7})]
    outer, rows, pos = b"", [], 200
    for k, s in enumerate(samples):
        rows.append({"tortilla:id": f"s{k}", "tortilla:offset": pos, "tortilla:length": len(s),
                     "tortilla:data_split": ["train", "test"][k]})
        outer += s
        pos += len(s)
    buf = io.BytesIO()
    pd.DataFrame(rows).to_parquet(buf)
    head = b"#y" + struct.pack("<QQ", 200 + len(outer), len(buf.getvalue()))
    path = tmp_path / "x.tortilla"
    path.write_bytes(head + b"\0" * (200 - len(head)) + outer + buf.getvalue())
    t = TortillaFile([path, path])                       # two parts: indices concatenate
    assert len(t.index) == 4 and t.index["tortilla:data_split"].tolist() == ["train", "test"] * 2
    assert t.items(0) == {"a": b"hello", "b": b"world!"}
    assert t.items(3) == {"a": b"x" * 7}


def test_remap_ignores_unlisted_codes():
    label = np.array([[0, 1, 2, 3], [19, 255, 1, 0]], np.uint8)
    out = remap(label, {0: 0, 1: 1, 2: 2})
    assert out.tolist() == [[0, 1, 2, IGNORE], [IGNORE, IGNORE, 1, 0]]


def test_to_db_fills_missing_with_band_median():
    p = np.full((2, 3, 3), 0.1, np.float32)
    p[1] = 0.01
    p[0, 0, 0], p[1, 2, 2] = np.nan, 0.0
    db, missing = to_db(p)
    assert np.allclose(db[0, 1, 1], -10) and np.allclose(db[1, 1, 1], -20)
    assert np.allclose(db[0, 0, 0], -10) and np.allclose(db[1, 2, 2], -20)   # filled
    assert missing.sum() == 2 and missing[0, 0] and missing[2, 2]


def test_fotw_window_picks_lower_blue():
    a, b = np.full((4, 8, 8), 500.0), np.full((4, 8, 8), 500.0)
    b[2] = 6000                                           # window B cloudy (blue is band 2: R, G, B, NIR)
    assert fotw_window(a, b) == 0 and fotw_window(b, a) == 1


def test_pastis_date_rules():
    t = 4
    s2 = np.full((t, 10, 8, 8), 800, np.int16)
    dates = np.array([20190115, 20190610, 20190720, 20190910])
    s2[1, 0], s2[2, 0] = 600, 400                         # both summer; date 2 has lower blue
    assert pastis_date(s2, dates) == (2, "summer")
    s2[2, :, :2] = -10000                                 # date 2 now 25% invalid -> date 1
    assert pastis_date(s2, dates) == (1, "summer")
    s2[1, :, :2] = -10000                                 # no valid summer date -> any date, lowest blue
    s2[0, 0] = 700
    assert pastis_date(s2, dates) == (0, "any_date")
    s2[[0, 3], :, :1] = 0                                 # nothing >= 99% valid -> most valid
    assert pastis_date(s2, dates)[1] == "most_valid"


def test_window_sizes():
    assert TASKS["pastis"].window == 128 and TASKS["sen1floods11"].window == 224
    assert window_grid(128, 128, "val", 128) == [(0, 0)] and window_grid(128, 128, "train", 128) == [(0, 0)]
    assert len(window_grid(512, 512, "train", 224)) == 4 and len(window_grid(512, 512, "val", 224)) == 9
    assert TASKS["cloudsen12"].train_windows_per_chip == 1


def test_conv_heads_checkpoint_roundtrip():
    heads = GroupedConvHeads([0, 1], in_ch=5, out_ch=3)
    heads.out_scale.fill_(2.0)
    x = torch.randn(2, 5, 16, 16)
    again = GroupedConvHeads.from_checkpoint(heads.checkpoint())
    torch.testing.assert_close(again.shared(x), heads.eval().shared(x))
