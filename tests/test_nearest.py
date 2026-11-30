"""E5 (Part 2c): the no-upsampling baseline reads each pixel's own patch vector."""

import numpy as np
import torch

from eoup.data.windows import WINDOW
from eoup.eval.part1 import TrainSet
from eoup.upsamplers.released import nearest


def test_nearest_sampled_matches_nearest_maps():
    g = torch.Generator().manual_seed(0)
    n, d, k = 3, 5, 50
    feats = torch.randn(n, d, 14, 14, generator=g).half()
    pix = torch.randint(0, WINDOW * WINDOW, (n, k), generator=g)
    pix[0, :4] = torch.tensor([0, 15, 16, WINDOW * WINDOW - 1])   # patch edges and the last pixel
    ts = TrainSet(spec=None, subset="S2", rows=np.arange(n), feats=feats, labels=torch.zeros(n, WINDOW, WINDOW),
                  pix=pix, cache=None)
    got = ts.nearest_sampled(chunk=2)
    up = nearest(feats.float(), (WINDOW, WINDOW)).flatten(2)        # (N, D, 224*224)
    want = torch.gather(up, 2, pix[:, None, :].expand(-1, d, -1)).transpose(1, 2).half()
    torch.testing.assert_close(got, want)
    # pixel 15 is still in patch 0, pixel 16 in patch 1 (first row)
    torch.testing.assert_close(got[0, 1], feats[0, :, 0, 0])
    torch.testing.assert_close(got[0, 2], feats[0, :, 0, 1])
