# Part 2d validation gate: four GEO-Bench-2 datasets on TerraMind-base

**Status:** validation complete (2026-12-01). All numbers are **validation**. Test is not scored; it waits for the PI.

**Plan:** [PART2D_PLAN.md](../PART2D_PLAN.md) (D52–D55).

**Tables:** `results/base_report/summary_val.md`, `scores_val.csv`, `gains_val.csv`. These now hold the Part 2c tasks plus the four new ones.

## 1. What ran

| Job | What it did, in plain words | Billed GPU-h |
| --- | --- | --- |
| Smoke test (J20) | Every new piece on a few chips per dataset; checked that the window-size change leaves the recorded TerraMind-tiny validation scores unchanged (18 of 18 identical); timed Upsample Anything with several processes per GPU (no gain). Found that NAF cannot run on 128-px PASTIS chips. | 1.41 |
| Validation job (J21) | Feature caches; Upsample Anything fits; every linear-head method (3 seeds); raw bands with a conv head; no upsampling; ours and the guidance control; perfect-patch-label ceilings; UPerNet plain and with our features (1 seed) scored with our scorer. | 33.35 |
| **Total** | Cap 45 GPU-h | **34.76** |

**What failed:** the two PASTIS UPerNet runs. Our config file `pastis.yaml` had the same name as PANGAEA's own, so Hydra loaded PANGAEA's, which expects the original PASTIS files. This is fixed: GEO-Bench-2 configs are now named `gb2_<task>.yaml`, and Hydra was checked to load ours for all four datasets. The two runs (≈ 0.8 GPU-h) go into the test job. All linear-head results for PASTIS are complete.

**Cost overrun:** J21 cost 33.4 GPU-h against my estimate of ≈ 27. The last two chains (CloudSEN12 and FTW heads, ≈ 4 h each) ran while the other two GPUs were idle for about 2 hours. The test job is packed to avoid this.

## 2. Results (validation; boundary F1 at 1 px / mIoU, linear heads, 3-seed means)

"Perfect patch labels" is the best any prediction without upsampling can do, computed from the labels. "—" means the method cannot run: RGB-guided methods on radar (Kuro Siwo), and NAF on 128-px chips (PASTIS).

| Task | No upsampling | Perfect patch labels | Bilinear | Guided filter | JBU | AnyUp (paper) | NAF | Upsample Anything | JAFAR | FeatUp | UPLiFT | Raw bands, linear | Raw bands, conv head | **Ours** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FTW | 16.4 / 45.9 | 23.3 / 58.5 | 16.4 / 46.7 | 22.3 / 47.3 | 32.0 / 47.3 | 29.8 / 47.6 | 26.4 / 47.1 | 34.2 / 47.1 | **37.3** / 47.7 | 18.3 / 47.1 | 17.3 / 47.2 | 17.0 / 46.7 | 34.7 / **51.9** | 33.9 / 47.8 |
| Kuro Siwo (S1) | 16.9 / 50.6 | 31.9 / 81.7 | 20.5 / 52.1 | 22.5 / 52.5 | 35.0 / 54.5 | — | — | — | — | — | — | 24.3 / 52.7 | **36.5 / 55.4** | 29.1 / 53.2 |
| CloudSEN12 | 23.1 / 66.4 | 33.6 / 86.6 | 30.1 / 68.9 | 36.7 / 69.5 | 40.4 / 69.2 | 40.8 / 69.5 | 36.6 / 69.4 | 38.8 / 68.3 | 38.8 / 68.9 | 34.2 / **69.6** | 27.0 / 68.5 | 33.6 / 69.5 | **42.0** / 69.3 | 40.2 / 69.3 |
| PASTIS | 28.5 / 20.7 | 34.8 / 53.1 | 33.3 / 22.7 | 40.9 / 24.4 | 58.4 / 25.2 | 55.0 / 24.9 | — | 62.3 / 21.3 | **66.6** / 25.2 | 34.9 / 23.6 | 30.1 / 22.0 | 42.3 / 23.4 | 61.0 / **32.5** | 60.8 / 26.0 |

**Pre-registered comparisons for ours, boundary F1 (1 px), 95% paired bootstrap intervals; \* = excludes 0.** "Best fixed" is the best classical filter or released upsampler on validation boundary F1.

| Task | vs bilinear | vs no upsampling | vs best fixed | vs JAFAR |
| --- | --- | --- | --- | --- |
| FTW | +17.5\* [16.9, 18.1] | +17.5\* | −0.3 n.s. (Upsample Anything) | −3.4\* [−4.0, −2.8] |
| Kuro Siwo | +8.6\* [6.5, 10.8] | +12.2\* | −5.8\* (JBU) | — |
| CloudSEN12 | +10.1\* [9.2, 11.1] | +17.2\* | −0.6 n.s. (AnyUp, paper) | +1.4\* [0.7, 2.2] |
| PASTIS | +27.5\* [27.0, 28.1] | +32.3\* | −1.5\* (Upsample Anything) | −5.8\* [−6.4, −5.2] |

**Against the expectations written down before the run** (plan section 4):
- **Large gains over bilinear on FTW and Kuro Siwo:** met on FTW (+17.5); smaller on Kuro Siwo (+8.6).
- **Ours may tie JBU on Kuro Siwo:** worse. JBU leads ours by 5.8.
- **Smaller gains with false edges on PASTIS:** wrong. PASTIS gave the largest gain (+27.5). Boundary precision is 64%, the same as the classical filters.
- **Ours is not the best feature upsampler on any of the four.** JAFAR leads on FTW and PASTIS; JBU on Kuro Siwo; on CloudSEN12 ours ties AnyUp and JBU and is 1.4 above JAFAR. Raw bands with a conv head lead or tie everywhere on boundary F1 (FTW, PASTIS within 1 point).
- **Ours beats the perfect-patch-label ceiling** (the best possible without upsampling) on FTW (+10.6\*), CloudSEN12 (+6.6\*) and PASTIS (+26.0\*). It does not on Kuro Siwo (−2.7, n.s.).
- **mIoU:** ours has the best mIoU among the feature upsamplers on FTW (47.8) and PASTIS (26.0). The gains over bilinear are small: +0.4 to +3.3.

**The guidance control works as before:** fed another chip's image, ours drops in mIoU on all three RGB datasets (FTW 46.2 vs 47.8; CloudSEN12 65.9 vs 69.3; PASTIS 19.0 vs 26.0). So the sharpening comes from the chip's own image.

### UPerNet (reference only, D51; 1 seed, so the intervals cover chip sampling only)

| Task | UPerNet BF1 / mIoU | UPerNet + ours | Ours vs plain: BF1; mIoU |
| --- | --- | --- | --- |
| FTW | 50.5 / 54.9 | 51.4 / 55.1 | +0.9\* ; +0.3\* |
| Kuro Siwo | 39.3 / 57.4 | 38.2 / 58.2 | −1.1 n.s. ; +0.8 n.s. |
| CloudSEN12 | 48.7 / 72.3 | 43.4 / 72.6 | −5.4\* ; +0.3 n.s. |
| PASTIS | failed (config clash, fixed) | | |

As in Part 2c, the decoder draws sharper boundaries than any linear head, and our features add little inside it. On CloudSEN12 they cost 5.4 boundary F1, because boundary precision drops from 51% to 39%.

## 3. Surprises and issues

1. **Weaker than in Part 2c.** On Sen1Floods11, ours was the best feature upsampler by 7–10 points. Here it is second or tied on the three RGB datasets and clearly behind JBU on radar. The data say the boundary story holds against bilinear and the patch-level ceiling, but not against the strongest image-guided baselines.
2. **NAF** cannot run at 128 px (D55); PASTIS reports it as "—".
3. **Budget.** Part 2d has spent 34.8 GPU-h. The test job needs ≈ 15 GPU-h:
   - Upsample Anything fits on the test windows (≈ 9 GPU-h of work), the largest item;
   - applying the fitted kernels;
   - scoring;
   - the two PASTIS UPerNet runs.

   The projected total is ≈ 50 GPU-h, above the 45 cap. The account has **929 core-h (≈ 58 GPU-h) left for the whole group**: we used ≈ 556 core-h since yesterday morning and other members ≈ 590.

## 4. Decision for the PI

Score test once with the validation choices (D38 rules)? Options:

| Option | Contents | Part 2d total | Share of the group's 929 core-h |
| --- | --- | --- | --- |
| **A (recommended)** | Full test as pre-registered, incl. Upsample Anything; plus the two PASTIS UPerNet runs | ≈ 50 GPU-h (cap → 52) | ≈ 26% (≈ 240 core-h) |
| B | Test without Upsample Anything on FTW and CloudSEN12 (it stays in validation) | ≈ 40 GPU-h (within cap) | ≈ 9% (≈ 85 core-h) |
| C | No test; report the four datasets as validation only | 34.8 GPU-h | 0 |

A is the only option that keeps the pre-registered "vs best fixed" comparison on FTW intact, because Upsample Anything is FTW's best fixed method.
