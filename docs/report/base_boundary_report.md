# Sharper boundaries from frozen TerraMind-base features (Part 2c report)

*Project: eo-feature-upsampler · 2026-12-01 · Plan: [PART2C_PLAN.md](../PART2C_PLAN.md) (D48–D50) · Validation gate: [G2c_val.md](../gates/G2c_val.md) · Tables and figures: `results/base_report/` (`scripts/base_report_summary.py`, `scripts/base_report_figures.py`)*

*Update 2026-12-03: four GEO-Bench-2 datasets (Fields of The World, Kuro Siwo, CloudSEN12, PASTIS) were added as a pre-registered test (Part 2d). Results: [G2d_test.md](../gates/G2d_test.md) and the [technical report](technical_report.md), §8. This report keeps the Part 2c scope.*

All numbers are **test** scores unless marked otherwise. Every method was set up on validation and scored on test once. Intervals are 95% paired-bootstrap intervals over chips; "\*" means the interval excludes 0 and "n.s." means not significant.

## Summary

We ask whether a learned, image-guided feature upsampler sharpens the class boundaries that a frozen TerraMind-base encoder can produce. We measure this with boundary F1 (BF1), with mIoU and the pixel F-score (mF1) alongside, and we report a regression task in full.

1. **With a linear head, our upsampler sharpens boundaries on every task.**
   - BF1 rises over bilinear upsampling by +4 to +37 points.
   - On flood mapping it reaches **66.3 BF1**. The best possible prediction without upsampling (perfect labels for every 16-px patch) reaches only 22.5, and bilinear reaches 29.7.
2. **It is the best feature upsampler for boundaries on flood mapping, but not everywhere.** On flood mapping (S2 input) it beats:
   - JAFAR trained for TerraMind-base: +7.0\* BF1;
   - Upsample Anything: +11.9\*;
   - every other trained, released or classical method.

   On burn scars and on S1-only flood mapping it ties the best classical or released method. On cashew it is 2–4 BF1 behind JAFAR and Upsample Anything, but 5–7 mIoU ahead. On SA-crop it is 1.1 BF1 behind the guided filter.
3. **The gain comes from the image.** With another chip's image as guidance, flood-mapping BF1 falls from 66.3 to 30.9, the level of bilinear.
4. **The weakness is false edges.** Boundary recall rises everywhere (flood mapping: 19% → 61%). But on burn scars and SA-crop, boundary precision stays very low (17% and 9%).
5. **mIoU and mF1 gains are smaller:** +0.3 to +3.5 mIoU over bilinear. mF1 moves with mIoU.
6. **Regression (biomass):**
   - RMSE falls by 6.2\* Mg/ha against bilinear, and R² rises from 0.44 to 0.56.
   - JAFAR ties on S2 and is better by 0.25\* RMSE on S1+S2.
   - The gain is concentrated in the low-biomass quintiles.
7. **Inside a real decoder (TerraMind-base + UPerNet), our features add little.**
   - BF1 +1.2\* on flood mapping and +0.25\* on cashew; RMSE −0.59\* on biomass.
   - BF1 −1.3\* on burn scars and −0.4\* on SA-crop.
   - mIoU is flat, and the validation gain on marine pollution (+2.1\*) did not hold on test (+0.7, n.s.).
   - Plain UPerNet already draws sharper boundaries than any linear head, except raw bands with a conv head on flood mapping.

**What we conclude.** For linear evaluation of frozen features, which is how geospatial foundation models are usually probed, the upsampler is a large and real improvement in boundary quality. It is not a substitute for a decoder, and it adds little on top of one.

## 1. Scope and framing

**Scope.** This report covers one encoder, **frozen TerraMind-base**. The TerraMind-tiny study (Parts 1–2b) is documented in the [technical report](technical_report.md) and is not repeated here.

**Lead metric.** For segmentation, the report leads with **boundary F1 (BF1)** and gives mIoU and the pixel F-score (mF1) next to it. For regression (BioMassters), it reports the full set of error measures. The reasons for leading with BF1:
- **It shows what an upsampler changes.** Upsampling moves class boundaries from the 16-px patch grid to the pixel grid. mIoU barely registers that, because boundary pixels are a small share of all pixels.
- **It separates methods better.** In Part 1, the released upsamplers differed by less than 0.5 mIoU on Sen1Floods11, but by 11 BF1 points.

**What was and was not pre-registered.** This choice was made after the Part 2b test, so the report states it plainly:
- **BF1 was reported from the start.** It has been in every segmentation table since gate G0 (D29, 2026-11-24), before any upsampler was trained and before any test score existed.
- **The success criteria were not BF1.** G2's pre-registered conditions used mIoU and RMSE, and so did the choice of the frozen model (C_base). On TerraMind-base, G2 condition 1 is **not met** (D47).
- **No selection bias.** Because BF1 played no part in any selection, the BF1 results carry no selection bias.
- **Losses are shown.** Every task, subset and baseline is reported, including those where our upsampler ties or loses on BF1.

**New in this report.** All of these were pre-specified in the plan before they ran:
- **No upsampling:** a linear head on nearest-neighbour features, which gives one prediction per 16-px patch. Also, the best score any such prediction can reach (perfect patch labels).
- **Trained literature upsamplers:** JAFAR, FeatUp and UPLiFT, trained for TerraMind-base.
- **Guidance control:** our upsampler run with another chip's guidance image.
- **A real decoder:** TerraMind-base + UPerNet with and without our upsampled features (plan step 2.12(b)).

## 2. Setup

### 2.1 Encoder and upsampler

- **Encoder:** TerraMind-base v1 (768-d, 16-px patches, 12 blocks), frozen.
  - Sentinel-2 and Sentinel-1 tokens are merged by mean.
  - Inputs are standardized with TerraMind's pretraining statistics (D6).
- **Our upsampler (C_base):** AnyUp's architecture with separate input layers for the S2 bands and S1 VV/VH.
  - Initialized from AnyUp.
  - Trained for 60k steps on 50,000 TerraMesh tiles with the crop-magnification objective, using TerraMind-base's own features as targets.
  - Selected on validation (D46) and frozen (`results/step_2_8_freeze_base.json`).
  - It upsamples the last-block feature map (14×14) to one 768-d vector per pixel (224×224).

### 2.2 Tasks

| Task | Labels | Classes | Inputs (subsets) | Chips val / test | Note |
| --- | --- | --- | --- | --- | --- |
| Sen1Floods11 (flood mapping) | hand-labelled water | 2 | S1, S2, S1+S2 | 89 / 90 | 512² chips |
| MADOS (marine pollution) | 15 classes | 15 | S2 | 642 / 728 | no BF1: 452 boundary pixels in the whole test split (D29) |
| HLS Burn Scars | burn scar | 2 | S2 | 54 / 264 | 30 m pixels |
| GEO-Bench m-cashew-plant | plantation types | 5 | S2 | 400 / 50 | 50 test chips |
| GEO-Bench m-SA-crop-type | crop types | 9 | S2 | 1,000 / 1,000 | 42% of pixels unlabelled |
| AI4SmallFarms | field boundaries | 2 | S2 | 8 / 10 | uninformative for every linear-head method; tables only |
| BioMassters (above-ground biomass) | Mg/ha per pixel | regression | S1, S2, S1+S2 | 869 / 2,773 | single date (March) |

Data handling, band mapping and units: [docs/data.md](../data.md).

### 2.3 Methods

All methods except the decoders use the same **linear head**, trained on the method's features with identical settings:
- 2,048 sampled pixels per training window;
- AdamW, lr 1e-4, 80 epochs;
- 3 seeds.

| Group | Methods |
| --- | --- |
| No upsampling | nearest neighbour: each pixel takes its own patch's vector |
| Fixed upsampling | bilinear |
| Classical edge-aware filters (on the bilinear head's scores, settings tuned on validation) | guided filter, joint bilateral upsampling (JBU) |
| Released natural-image upsamplers (RGB guidance) | AnyUp (paper and multi-backbone weights), NAF, Upsample Anything (UA) |
| Literature upsamplers trained for TerraMind-base (RGB guidance; authors' code and defaults, capped at our training time, 200 min on one H100) | JAFAR (full 100k steps), UPLiFT (full 40k steps), FeatUp (JBU variant; 3,527 of 29,572 steps, see §8) |
| Raw-band baselines | bilinear features + the standardized raw bands, with a linear head and with a small conv head (two 3×3 convolutions, 64 channels) |
| Ours | C_base, linear head; and the same with another chip's guidance image (control) |
| Decoders (PANGAEA training, frozen encoder, 3 seeds) | UPerNet; UPerNet + raw bands; UPerNet + our features |

**The decoder arms** differ only in what joins UPerNet's 1/4-resolution fused feature map before its 1×1 classifier:
- that map is upsampled bilinearly to 224;
- then nothing (plain UPerNet), the raw bands, or our 224×224 features of the encoder's last block is concatenated to it.

Because the classifier is linear, arms 2 and 3 equal plain UPerNet's output plus a jointly trained linear head on the extra features (`eoup.eval.pangaea_fusion`). Each decoder keeps its best epoch on validation, as PANGAEA does. BioMassters decoders train for 20 epochs, the others for PANGAEA's 80.

### 2.4 Metrics

All metrics are computed from counts summed over the chips of a split, so they are dataset-level scores, not means of per-chip scores.

- **Boundary F1 at r px (r = 1, 2).**
  - **Boundary pixel:** a valid pixel with a valid 4-neighbour of a different label. This is computed in the label map and, separately, in the prediction map.
  - **Precision:** the share of predicted boundary pixels that lie within r px (square dilation) of a true boundary pixel.
  - **Recall:** the share of true boundary pixels that lie within r px of a predicted one.
  - **BF1:** their harmonic mean.
  - **Class-blind:** a boundary between any two classes counts; the classes on either side are not checked.
  - At 10 m pixels, 1 px is 10 m; on HLS it is 30 m.
- **mIoU:** the mean over classes of TP / (TP + FP + FN).
- **mF1 (pixel F-score):** the mean over classes of 2·TP / (2·TP + FP + FN).
  - A class that is labelled but never predicted counts as 0.
  - Per class, F1 = 2·IoU / (1 + IoU), so mF1 ranks methods almost exactly as mIoU does. It is given for comparison with the literature.
  - For binary tasks, the main class's IoU and F1 (water, burn scar) are in the CSVs.
- **Regression:**
  - RMSE, MAE and bias (Mg/ha);
  - R² = 1 − SSE / SST over all scored pixels of the split;
  - RMSE per target quintile, with quintile edges from the validation labels.

### 2.5 Protocol and statistics

- **Windows:** fixed 224×224. At evaluation, overlapping windows are averaged.
  - On every reported task, window offsets are multiples of 16 px. So the patch grids of overlapping windows coincide, and the no-upsampling baseline stays a 16-px block map.
- **Selection:** every choice is made on validation. Test is scored once (D38 protocol), after the validation gate (D50).
- **Scoring:** decoders are scored with the same scorer, on the same windows, as the linear-head methods, so they pair in the bootstrap.
  - Our scorer and PANGAEA's evaluator agree on a decoder checkpoint (78.63 vs 78.65 mIoU).
- **Statistics:** gains come from a paired bootstrap over chips: 1,000 resamples, one shared set per task and subset, seeds averaged.
- **Checks:**
  - The rebuilt TerraMind-base feature caches reproduce all 14 recorded validation scores exactly.
  - The test script reproduces the validation scores of the new heads exactly.

## 3. Segmentation results

### 3.1 Boundary F1 (1 px)

Figure: `results/base_report/fig_bf1_test.png`. "Patch labels" = perfect patch-level labels without upsampling, computed from labels only.

| Task | No upsampling | Patch labels | Bilinear | Best classical / released | JAFAR | FeatUp | UPLiFT | Raw bands, linear | Raw bands, conv head | **Ours** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Sen1Floods11 S2 | 20.7 | 22.5 | 29.7 | 54.5 (UA) | 59.3 | 28.9 | 27.2 | 50.4 | 79.8 | **66.3** |
| Sen1Floods11 S1+S2 | 20.2 | 22.5 | 29.0 | 53.3 (UA) | 58.3 | 28.1 | 26.6 | 59.1 | 79.0 | **61.9** |
| Sen1Floods11 S1 | 15.1 | 22.5 | 20.7 | 44.8 (JBU) | — | — | — | 36.5 | 47.6 | 44.6 |
| HLS Burn Scars | 15.1 | 33.9 | 16.0 | 25.2 (AnyUp) | 17.0 | 16.5 | 17.0 | 16.7 | 23.0 | 25.1 |
| GEO-Bench cashew | 29.4 | 34.8 | 34.5 | 68.6 (UA) | 70.0 | 33.7 | 27.0 | 58.3 | 73.4 | 66.5 |
| GEO-Bench SA-crop | 10.2 | 26.9 | 12.1 | 17.3 (guided filter) | 14.0 | 13.9 | 15.6 | 12.5 | 13.0 | 16.2 |

(—: methods that need an RGB guidance image cannot run on S1 alone.)

**Gain of ours in BF1:**

| Task | vs bilinear | vs best classical / released | vs JAFAR | vs raw bands, linear | vs raw bands, conv head |
| --- | --- | --- | --- | --- | --- |
| Sen1Floods11 S2 | +36.6\* [31.7, 40.3] | +11.9\* [8.6, 15.1] | +7.0\* [4.6, 9.6] | +16.0\* | −13.5\* |
| Sen1Floods11 S1+S2 | +32.9\* [27.9, 36.7] | +8.6\* [5.8, 12.0] | +3.6\* [1.5, 6.3] | +2.8\* | −17.1\* |
| Sen1Floods11 S1 | +24.0\* [19.4, 27.9] | −0.2 n.s. [−1.4, 1.2] | — | +8.1\* | −2.9\* |
| HLS Burn Scars | +9.1\* [7.4, 10.7] | −0.2 n.s. [−0.8, 0.5] | +8.1\* | +8.4\* | +2.1\* |
| GEO-Bench cashew | +32.0\* [31.5, 32.6] | −2.2\* [−2.7, −1.6] | −3.5\* [−4.0, −3.0] | +8.1\* | −6.9\* |
| GEO-Bench SA-crop | +4.1\* [3.8, 4.5] | −1.1\* [−1.4, −0.8] | +2.2\* | +3.7\* | +3.2\* |

**What it shows:**
- **On flood mapping, ours is the best feature upsampler for boundaries, and by a wide margin over a perfect patch-level prediction** (66 vs 22.5). Only raw bands with a conv head are better. Those see the raw pixels through a 5×5 receptive field, a different kind of head.
- **On cashew, JAFAR and Upsample Anything draw slightly better boundaries** (+3.5 and +2.2 BF1) **but classify worse:** ours is +5.1\* mIoU over JAFAR and +7.1\* over Upsample Anything.
- **On burn scars, S1-only flood mapping and SA-crop,** ours ties or slightly trails a classical or released method. It stays below the patch-label line on burn scars and SA-crop.
- **FeatUp and UPLiFT trained for TerraMind-base barely sharpen boundaries** (27–29 BF1 on flood mapping, against 29.7 for bilinear).
- **2 px tolerance gives the same ranking.** On flood mapping S2, ours is 73.3 against 41.9 for bilinear (CSV: `boundary_F1_2px`).

### 3.2 mIoU and mF1

| Task | No upsampling | Bilinear | Best classical / released | JAFAR | Raw bands, linear | Raw bands, conv head | **Ours** | Ours vs bilinear (mIoU) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Sen1Floods11 S2 | 83.1 / 90.2 | 84.9 / 91.4 | 85.6 / 91.9 (UA) | 86.2 / 92.3 | 87.8 / 93.2 | 91.5 / 95.5 | **88.4 / 93.6** | +3.5\* [2.5, 4.5] |
| Sen1Floods11 S1+S2 | 82.7 / 90.0 | 84.4 / 91.1 | 85.1 / 91.6 (UA) | 85.9 / 92.1 | 88.1 / 93.5 | 91.4 / 95.4 | 87.2 / 92.9 | +2.8\* [1.9, 3.8] |
| Sen1Floods11 S1 | 77.5 / 86.3 | 79.1 / 87.5 | 81.0 / 88.8 (JBU) | — | 80.7 / 88.6 | 82.0 / 89.5 | 80.6 / 88.6 | +1.6\* [0.9, 2.3] |
| HLS Burn Scars | 76.5 / 85.4 | 77.9 / 86.4 | 78.4 / 86.8 (AnyUp) | 74.8 / 84.0 | 77.9 / 86.5 | 79.7 / 87.7 | 78.2 / 86.6 | +0.3\* [0.1, 0.5] |
| GEO-Bench cashew | 28.1 / 41.5 | 30.7 / 44.7 | 27.1 / 38.0 (UA) | 29.0 / 40.8 | 34.8 / 48.9 | 57.3 / 72.3 | 34.2 / 48.3 | +3.4\* [2.9, 3.9] |
| GEO-Bench SA-crop | 35.0 / 50.1 | 36.9 / 52.1 | 38.1 / 53.3 (guided filter) | 37.6 / 52.8 | 37.0 / 52.2 | 37.5 / 52.6 | **38.5 / 53.7** | +1.6\* [1.4, 1.7] |
| MADOS | 67.6 / 77.3 | 70.3 / 79.1 | 72.2 / 80.5 (AnyUp) | 69.9 / 79.1 | 70.3 / 79.1 | 66.5 / 76.2 | **72.3 / 80.6** | +2.0\* [0.2, 3.6] |

(Cells are mIoU / mF1; the "best classical / released" column is chosen by BF1, or by mIoU for MADOS.)

- **The mIoU gains are much smaller than the BF1 gains** (flood mapping S2: +3.5 mIoU against +36.6 BF1). Most pixels lie far from a boundary, and a patch-level prediction already gets them right.
- **mF1 adds no ranking information over mIoU** (§2.4); it is reported for comparison with the literature.
- **On MADOS, ours ties AnyUp** (+0.1, n.s.) **and beats JAFAR** (+2.4\*).

## 4. Where the boundary gain comes from

**1. Not from the patch grid.** The no-upsampling head, with one prediction per patch, scores 10–29 BF1. Even perfect patch labels give only 22.5 on flood mapping and 34.8 on cashew. Ours exceeds these by 30–45 points on both tasks. It places boundaries inside patches, which no patch-level classifier can do.

**2. From the guidance image.** Ours with another chip's image (same model and head type, linear head retrained):

| Task | BF1 / mIoU: ours | Ours with another chip's image | Difference |
| --- | --- | --- | --- |
| Sen1Floods11 S2 | 66.3 / 88.4 | 30.9 / 81.8 | +35.4\* BF1, +6.6\* mIoU |
| HLS Burn Scars | 25.1 / 78.2 | 17.9 / 75.9 | +7.2\* BF1 |
| GEO-Bench cashew | 66.5 / 34.2 | 47.1 / 26.6 | +19.3\* BF1 |
| GEO-Bench SA-crop | 16.2 / 38.5 | 11.6 / 37.0 | +4.6\* BF1 |
| MADOS (mIoU) | 72.3 | 60.8 | +11.5\* |
| BioMassters S2 (RMSE) | 48.76 | 59.09 | −10.3\* (better with its own image) |

With a wrong image, flood-mapping BF1 falls to the bilinear level and mIoU falls below bilinear. The sharp boundaries come from the image, not from the upsampler smoothing the features.

**3. From finding true edges, though not on every task.** Boundary precision and recall at 1 px, ours vs bilinear:

| Task | Precision: bilinear → ours | Recall: bilinear → ours |
| --- | --- | --- |
| Sen1Floods11 S2 | 62.4 → 72.8 | 19.5 → 60.9 |
| Sen1Floods11 S1+S2 | 61.8 → 67.8 | 18.9 → 56.9 |
| HLS Burn Scars | 18.6 → 17.5 | 14.1 → 44.2 |
| GEO-Bench cashew | 55.4 → 58.1 | 25.0 → 77.5 |
| GEO-Bench SA-crop | 8.1 → 9.4 | 23.9 → 57.1 |

- **Where ours wins (flood mapping, cashew),** it finds three times as many true boundaries and still raises precision.
- **On burn scars and SA-crop it also finds many more true boundaries, but most predicted boundaries are not in the labels.** Precision is 17% and 9%. These are false edges, consistent with the fine speckle visible in its feature maps. They cap BF1 on those tasks.
- **JAFAR shows the same pattern, worse:** precision 10% on burn scars and 8% on SA-crop.
- **Part of this is label-side.** Burn-scar labels are at 30 m and SA-crop leaves 42% of pixels unlabelled. Edges inside unlabelled areas are excluded from the score, but edges next to them are not.

**4. Multispectral guidance matters** (validation, from the base selection gate G1-base). The same model with an RGB-only input layer loses 10.0\* BF1 on flood mapping S2 and 8.3\* on S1+S2, and 2.3\* and 1.7\* mIoU.

## 5. Regression (BioMassters)

Figure: `results/base_report/fig_biomass_quintiles_test.png`.

| Subset | No upsampling | Bilinear | JAFAR | Raw bands, linear | **Ours** | Raw bands, conv head | UPerNet | UPerNet + ours |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S2: RMSE / R² | 56.63 / 0.40 | 54.95 / 0.44 | 48.73 / 0.56 | 49.46 / 0.55 | **48.76 / 0.56** | 42.11 / 0.67 | — | — |
| S1+S2: RMSE / R² | 55.46 / 0.43 | 53.68 / 0.46 | 47.61 / 0.58 | 48.11 / 0.57 | 47.86 / 0.57 | 39.64 / 0.71 | 40.71 / 0.69 | 40.12 / 0.70 |
| S1: RMSE / R² | 59.41 / 0.34 | 58.15 / 0.37 | — | 56.86 / 0.40 | 57.44 / 0.39 | 51.28 / 0.51 | — | — |

**Gains of ours (RMSE, negative = better):**

| Subset | vs bilinear | vs JAFAR | vs raw bands, linear |
| --- | --- | --- | --- |
| S2 | −6.19\* [−6.32, −6.06] | +0.03 n.s. | −0.70\* |
| S1+S2 | −5.82\* [−5.93, −5.71] | +0.25\* (JAFAR better) | −0.25\* |
| S1 | −0.72\* | — | +0.58\* (raw bands better) |

**Error by biomass level (S2; RMSE per quintile, lowest to highest biomass):**
- Bilinear: 36.9, 45.6, 35.8, 33.7, 96.9.
- Ours: 25.5, 36.7, 35.7, 35.1, 87.2.

Our gain is concentrated in the two lowest quintiles, where the boundary between little or no biomass and vegetation matters. In the fourth quintile ours is slightly worse than bilinear (35.1 vs 33.7). The highest quintile dominates RMSE for every method.

**Bias** is small for every method: at most 0.53 Mg/ha in absolute value for the linear heads (ours −0.03; joint bilateral upsampling −0.40 and −0.53). UPerNet + ours is −0.86. MAE: ours 30.3 vs bilinear 36.3 (S2).

## 6. Decoders: does the upsampler help UPerNet?

Three UPerNet versions with identical training (3 seeds), differing only in what joins UPerNet's last feature map before its classifier:

| Task | UPerNet: BF1 / mIoU | + raw bands | + ours | Ours vs plain UPerNet: BF1; mIoU | Ours vs + raw bands: BF1; mIoU |
| --- | --- | --- | --- | --- | --- |
| Sen1Floods11 S2 | 72.3 / 90.1 | 72.8 / 90.3 | 73.5 / 90.5 | +1.17\* [0.32, 1.79]; +0.39\* [0.06, 0.67] | +0.67 n.s.; +0.26 n.s. |
| Sen1Floods11 S1+S2 | 71.3 / 90.1 | 71.5 / 90.0 | 72.5 / 90.2 | +1.22\* [0.60, 1.77]; +0.11 n.s. | +1.03\*; +0.14\* |
| HLS Burn Scars | 41.4 / 84.7 | 41.3 / 84.7 | 40.1 / 84.7 | −1.30\* [−2.60, −0.15]; −0.02 n.s. | −1.17\*; −0.06 n.s. |
| GEO-Bench cashew | 96.6 / 87.2 | 96.7 / 87.4 | 96.8 / 87.4 | +0.25\*; +0.16\* | +0.11\*; −0.01 n.s. |
| GEO-Bench SA-crop | 20.9 / 40.1 | 21.0 / 40.0 | 20.5 / 40.1 | −0.42\*; −0.02 n.s. | −0.55\*; +0.06 n.s. |
| MADOS (mIoU) | 71.2 | 71.6 | 71.9 | +0.71 n.s. [−1.97, 2.57] | +0.35 n.s. |
| BioMassters S1+S2 (RMSE) | 40.71 | 40.36 | 40.12 | −0.59\* [−0.60, −0.57] | −0.24\* |

**What it shows:**
- **The decoder matters more than the upsampler.** Plain UPerNet beats our linear head on BF1 everywhere: flood mapping −6.0\*, burn scars −16.3\*, cashew −30.1\*, SA-crop −4.7\*. On cashew it also wins by 53 mIoU. The one exception is MADOS, where our linear head and UPerNet tie (+1.1, n.s.).
- **Adding our features to UPerNet gives small gains where the linear head gained most:** flood-mapping BF1 +1.2, cashew +0.25, biomass −0.6 RMSE.
- **Where our edges are noisy, adding them makes UPerNet's boundaries slightly worse:** burn scars −1.3, SA-crop −0.4. Precision on burn scars drops from 38.3 to 32.3.
- **Adding the raw bands changes almost nothing.** So where our features help, they carry information that the raw pixels do not.

**Validation vs test.**
- The marine-pollution decoder gain was +2.1\* on validation and +0.7 (n.s.) on test.
- The burn-scar decoder BF1 change was +0.3 (n.s.) on validation and −1.3\* on test.
- MADOS's test split is harder for every method: UPerNet 75.7 → 71.2.
- The linear-head results agree between validation and test (`results/base_report/val_vs_test.csv`). For example, flood-mapping BF1 for ours is 63.2 on validation and 66.3 on test.

**G2 condition 5 on base.** The condition asks whether our upsampler, with a small conv head, comes within a set margin of UPerNet at lower cost, or whether adding it to UPerNet (step 2.12(b)) improves UPerNet.
- **Improves** in the main metric on 3 of 7 subsets: flood mapping S2 mIoU, cashew mIoU, biomass RMSE. All are small.
- **Significantly worse** in the main metric on none.
- **In BF1, worse** on burn scars and SA-crop.

The condition's wording does not say on how many tasks UPerNet must improve; the verdict is the PI's.

## 7. Trained literature upsamplers

JAFAR, FeatUp and UPLiFT were trained for TerraMind-base with their authors' code and defaults, on our TerraMesh tiles with RGB guidance. Each was capped at our upsampler's training time.

- **JAFAR** is the strongest.
  - Behind ours in BF1 on flood mapping (−7.0 / −3.6), burn scars (−8.1) and SA-crop (−2.2).
  - Ahead on cashew (+3.5 BF1, though −5.1 mIoU).
  - Biomass: equal on S2; better by 0.25\* RMSE on S1+S2.
  - On burn scars it falls 3.1 mIoU below bilinear (74.8 vs 77.9).
- **FeatUp** (12% of its default training) and **UPLiFT** (full training) barely move boundaries: 27–29 BF1 on flood mapping against 29.7 for bilinear, and 14–17 on burn scars and SA-crop.
  - Their mIoU is close to bilinear's.
  - On TerraMind-tiny, UPLiFT reached 36 BF1 on flood mapping (bilinear 27).
- **Ours vs the best trained method (BF1):** better on flood mapping, burn scars and SA-crop; worse on cashew.

## 8. Limitations

- **One encoder.** TerraMind-base only; the tiny results are in the technical report.
- **BF1 was not the selection criterion** (§1). C_base was selected on mIoU/RMSE.
- **False edges on two tasks.** On burn scars and SA-crop our upsampler adds many false boundaries; it is the main weakness of the boundary result.
- **Decoders.** With a full decoder, the upsampler's added value is small, and negative for BF1 on two tasks. No decoder was designed around full-resolution features; we only tested concatenation before UPerNet's classifier.
- **Raw bands with a conv head** remain ahead of every linear-head feature method on flood mapping and cashew, in both BF1 and mIoU.
- **FeatUp is under-trained** under the compute cap: 3,527 of 29,572 steps, because its objective runs the encoder five times per step. JAFAR and UPLiFT completed their default lengths.
- **Data limits:**
  - MADOS has too few boundary pixels for BF1.
  - The cashew test split has only 50 chips.
  - SA-crop leaves 42% of pixels unlabelled.
  - HLS labels are at 30 m.
- **S1-only inputs stay weak** (Part 2b). On S1-only flood mapping, ours ties joint bilateral upsampling.
- **Seeds.** Decoders and heads have 3 seeds; the upsamplers themselves are single training runs.
- **Biomass at 20 epochs.** The BioMassters decoders train for 20 epochs, not PANGAEA's 80. The earlier 80-epoch 1-seed reference, scored by PANGAEA's own evaluator, gave 40.1 RMSE, against 40.7 here with our scorer.

## 9. Future work

1. **Transfer across EO encoders: THOR, Prithvi and DOFA.**
   - **Within-encoder:** train the upsampler on each encoder and test it on the same encoder.
   - **Cross-encoder:** apply each trained upsampler, frozen and with no new parameters, to the other encoders. The feature-unification layer accepts any feature dimension.
2. **A universal EO upsampler.**
   - One model trained on several EO backbones and conditioned on ground-sampling distance.
   - It should work for any EO backbone, including ones it never saw.
   - The test: held-out encoders, with no new parameters.
3. **Fewer false edges.** An objective or regularizer that suppresses edges the encoder's features do not support. Burn scars and SA-crop are the test cases.

## 10. Cost

| Job | Contents | Billed GPU-h |
| --- | --- | --- |
| Smoke test (J17) | every new piece on one small task | 0.92 |
| Validation (J18) | cache rebuild; JAFAR, FeatUp, UPLiFT training; no-upsampling heads; 63 UPerNet runs; validation scoring | 30.05 |
| Test (J19) | test caches; all new methods scored once on test | 1.85 |
| **Total Part 2c** | cap 65 GPU-h | **32.82** (≈ 525 core-h) |

The shared account had 2,075 core-h left on the morning of 2026-12-01, before the test job.
