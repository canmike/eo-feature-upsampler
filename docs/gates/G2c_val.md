# Part 2c validation gate: TerraMind-base, led by boundary F1

**Status:** validation complete. On 2026-12-01 the PI approved scoring the new experiments once on test (D50); that test job (J19) is running. All numbers below are **validation**.

**Plan:** [PART2C_PLAN.md](../PART2C_PLAN.md) (D48, D49).

**Tables:**
- `results/base_report/summary_val.md`, `scores_val.csv`, `gains_val.csv`;
- figures from `scripts/base_report_figures.py --split val`.

## 1. What ran

| Job | What it did, in plain words | Billed GPU-h |
| --- | --- | --- |
| Smoke test (J17) | Short runs of every new piece on one small task, to catch errors before the long job. Found one bug: UPLiFT's end-of-training check ran out of GPU memory with 768-d features. Fixed by checking on 4 tiles. | 0.92 |
| Validation job (J18) | (1) Rebuilt the TerraMind-base feature caches, which had been deleted to save disk space. (2) Trained JAFAR, FeatUp and UPLiFT for TerraMind-base with their authors' code, each capped at our upsampler's training time (200 min). (3) Trained the no-upsampling heads. (4) Prepared the features for the guidance control. (5) Trained UPerNet three ways (plain, with raw bands, with our features), 3 seeds each, on 7 task subsets: 63 runs. (6) Scored everything on validation. | 30.05 |
| **Total so far** | Cap: 65 GPU-h | **30.96** |

**Checks:**
- **Rebuilt caches.** Saved validation heads re-scored on the rebuilt caches reproduce **all 14 recorded validation scores exactly** (bilinear and C_base on Sen1Floods11, MADOS and BioMassters).
- **Decoder scoring.** For a decoder checkpoint, our scoring code and PANGAEA's own evaluator agree: 78.63 vs 78.65 mIoU (smoke test).

**Training lengths of the literature upsamplers:**
- JAFAR: its full default length, 100k steps.
- UPLiFT: its full default, 40k steps.
- FeatUp: only 3,527 of its 29,572 default steps (12%) within the cap. Its objective runs the encoder five times per step (0.29 steps/s on TerraMind-base).

## 2. Results (validation)

### 2.1 Boundary F1 (1 px) / mIoU with a linear head

"Best fixed" is the best of the classical filters and released upsamplers. "Perfect patch labels" is the best any prediction without upsampling can do; it is computed from labels only.

| Task | No upsampling | Perfect patch labels | Bilinear | Best fixed | JAFAR | FeatUp | UPLiFT | Raw bands, linear | Raw bands, conv head | **Ours** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Sen1Floods11 S2 | 19.6 / 82.8 | 23.0 / 86.3 | 28.8 / 84.8 | 50.0 / 85.0 (UA) | 53.3 / 85.5 | 27.4 / 84.9 | 26.5 / 84.9 | 48.3 / 87.7 | 76.0 / 91.1 | **63.2 / 88.3** |
| Sen1Floods11 S1+S2 | 19.4 / 82.9 | 23.0 / 86.3 | 29.0 / 84.7 | 50.4 / 85.0 (UA) | 54.2 / 85.8 | 28.1 / 84.9 | 26.3 / 84.7 | 58.0 / 88.3 | 75.9 / 90.9 | **60.7 / 87.4** |
| Sen1Floods11 S1 | 14.6 / 77.6 | 23.0 / 86.3 | 21.2 / 79.2 | 43.3 / 81.0 (JBU) | — | — | — | 36.4 / 80.7 | 45.9 / 81.6 | 42.8 / 80.6 |
| HLS Burn Scars | 14.4 / 76.6 | 33.5 / 93.7 | 14.7 / 78.1 | 26.1 / 78.8 (JBU) | 16.3 / 74.8 | 15.6 / 78.5 | 16.2 / 78.8 | 15.4 / 78.2 | 26.7 / 82.9 | 23.8 / 78.8 |
| GEO-Bench cashew | 28.9 / 36.1 | 35.6 / 53.2 | 33.6 / 39.2 | 63.7 / 36.6 (UA) | 65.2 / 38.0 | 33.5 / 39.9 | 26.8 / 37.4 | 55.5 / 42.8 | 71.6 / 60.9 | 62.9 / 41.0 |
| GEO-Bench SA-crop | 10.7 / 37.4 | 27.9 / 90.3 | 12.3 / 39.3 | 17.3 / 40.4 (guided filter) | 14.7 / 39.8 | 14.2 / 39.8 | 15.5 / 40.4 | 12.6 / 39.3 | 12.9 / 39.9 | 16.5 / 40.6 |
| MADOS (mIoU only) | 72.2 | 93.0 | 72.3 | 75.4 (AnyUp) | 73.4 | 72.6 | 71.8 | 72.1 | 74.6 | **76.0** |

(—: methods that need an RGB image cannot run on S1 alone. UA = Upsample Anything. JBU = joint bilateral upsampling.)

**Gain of ours** in boundary F1 (95% intervals; \* = excludes 0):

| Task | vs bilinear | vs no upsampling | vs best fixed | vs JAFAR |
| --- | --- | --- | --- | --- |
| Sen1Floods11 S2 | +34.4\* [31.2, 37.3] | +43.6\* | +13.2\* (UA) | +9.9\* [7.6, 12.4] |
| Sen1Floods11 S1+S2 | +31.7\* | +41.3\* | +10.3\* (UA) | +6.6\* |
| Sen1Floods11 S1 | +21.6\* | +28.2\* | −0.5 n.s. (JBU) | — |
| HLS | +9.1\* | +9.4\* | −2.3 n.s. (JBU) | +7.5\* |
| Cashew | +29.3\* | +34.1\* | −0.7\* (UA) | −2.2\* (mIoU +3.0\* for ours) |
| SA-crop | +4.2\* | +5.8\* | −0.8\* (guided filter) | +1.8\* |

**What it shows:**
- **On flood mapping, ours draws boundaries that no prediction without upsampling can reach.** It scores 63 vs 23 with perfect patch labels. It is the best feature upsampler there and is beaten only by raw bands with a conv head.
- **On cashew it is also above the patch-level ceiling** (63 vs 36). Upsample Anything and JAFAR are about 1–2 points higher on boundary F1 but lower on mIoU.
- **On HLS and SA-crop it stays below the patch-level ceiling** and ties or loses to the classical filters.
- **The cause is false edges.** Ours raises boundary recall everywhere (flood mapping S2: from 19 to 57; HLS: from 14 to 46). But on HLS and SA-crop its boundary precision is very low (16% and 10%). It draws many edges that are not in the labels, consistent with the speckle texture seen in its feature maps.
- **On flood mapping the gain comes from both.** Precision rises from 60 to 71 and recall from 19 to 57.

### 2.2 Literature upsamplers trained for TerraMind-base

- **JAFAR** is the strongest of the three. It is below ours in boundary F1 on flood mapping, HLS and SA-crop, and above ours on cashew.
  - Biomass: tied on S2 (48.58 vs 48.58 RMSE) and better on S1+S2 by 0.27\* RMSE, as on tiny.
- **FeatUp** (12% of its default training) and **UPLiFT** barely sharpen boundaries on flood mapping (27, against 29 for bilinear). On tiny, UPLiFT reached 36 (bilinear 27).

### 2.3 Decoders: TerraMind-base + UPerNet, with and without our features

The three UPerNet versions are trained identically (3 seeds) and differ only in what joins UPerNet's last feature map before its classifier: nothing, the raw bands, or our upsampled features.

| Task | UPerNet: BF1 / mIoU | + raw bands | + ours | Ours vs plain UPerNet: BF1; mIoU |
| --- | --- | --- | --- | --- |
| Sen1Floods11 S2 | 70.3 / 90.2 | 70.4 / 90.3 | 71.7 / 90.8 | +1.3\* [0.8, 1.9]; +0.55\* [0.39, 0.74] |
| Sen1Floods11 S1+S2 | 69.0 / 90.1 | 69.5 / 90.1 | 70.8 / 90.3 | +1.8\*; +0.26\* |
| HLS | 44.1 / 88.2 | 43.9 / 88.1 | 44.4 / 88.2 | +0.3 n.s.; 0.0 n.s. |
| Cashew | 94.8 / 86.6 | 94.9 / 86.8 | 94.9 / 86.8 | +0.2\*; +0.2\* |
| SA-crop | 20.0 / 42.0 | 20.1 / 42.4 | 19.8 / 42.0 | −0.3 n.s.; −0.1 n.s. |
| MADOS (mIoU) | 75.7 | 75.3 | 77.8 | +2.1\* [0.6, 4.1] |
| BioMassters S1+S2 (RMSE) | 40.49 | 40.14 | 39.91 | −0.58\* (better) |

**What it shows:**
- **Inside a real decoder, our features still help,** significantly on flood mapping, cashew, MADOS and biomass, and more than the raw bands do. But the gains are small, except on MADOS.
- **The decoder itself matters more than the upsampler.** Plain UPerNet already beats every linear head on boundary F1 on HLS (44 vs ≤ 27), cashew (95 vs ≤ 72) and SA-crop (20 vs ≤ 17).
- **Two exceptions:**
  - On flood mapping, raw bands with a conv head (76) are still ahead of UPerNet (70).
  - On MADOS, our linear head (76.0) matches plain UPerNet (75.7).

### 2.4 Regression (BioMassters; RMSE in Mg/ha, R²)

| Subset | No upsampling | Bilinear | JAFAR | Raw bands, linear | **Ours** | Raw bands, conv head | UPerNet | UPerNet + ours |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S2 | 56.37 / 0.39 | 54.70 / 0.43 | 48.58 / 0.55 | 49.23 / 0.54 | **48.58 / 0.55** | 42.07 / 0.66 | — | — |
| S1+S2 | 55.19 / 0.42 | 53.42 / 0.46 | 47.35 / 0.57 | 47.83 / 0.56 | 47.62 / 0.57 | 39.49 / 0.70 | 40.49 / 0.69 | 39.91 / 0.70 |
| S1 | 58.35 / 0.34 | 57.09 / 0.37 | — | 55.75 / 0.39 | 56.37 / 0.38 | 50.42 / 0.51 | — | — |

## 3. Surprises and issues

1. **False edges limit our boundary F1 on HLS and SA-crop** (precision 16% and 10%). The report must say this; it is the main weakness of the boundary story.
2. **UPLiFT trained for TerraMind-base sharpens boundaries less than on tiny.** FeatUp is under-trained by design (12% of its default length).
3. **Decoders change the picture.** With UPerNet, the upsampler's added value is about +1–2 BF1 (flood mapping) and +2 mIoU (MADOS). The large boundary gains belong to the linear-head setting.
4. **Shared account balance:** 2,075 core-h on 2026-12-01, down from 3,647 the day before. About 495 core-h of that is ours; the rest is other members.

## 4. Decision (PI, 2026-12-01, D50)

Score the new experiments once on test with the validation choices: the no-upsampling heads, JAFAR/FeatUp/UPLiFT, the guidance control, and the three UPerNet versions. Cost ≈ 10 GPU-h. Then finish the report on test numbers.
