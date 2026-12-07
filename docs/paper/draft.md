# Sharper boundaries from frozen Earth-observation foundation models with a modality-aware feature upsampler

*Draft, 2026-12-03: TerraMind-base, boundary-F1 framing (D51), now with four GEO-Bench-2 datasets scored as a fixed in advance test (Part 2d, D52–D57). Numbers come from `results/base_report/` (`scripts/base_report_summary.py`). The full records are [docs/report/base_boundary_report.md](../report/base_boundary_report.md) (Part 2c), [docs/gates/G2d_test.md](../gates/G2d_test.md) (Part 2d) and the [technical report](../report/technical_report.md); decisions are in `docs/decisions.md` (D1–D57). Earlier drafts are in git history (TerraMind-tiny: 9db25e5).*

## Abstract

Frozen Earth-observation (EO) foundation models describe each 16×16-pixel patch with one feature vector. A linear probe on those features, the usual way such models are evaluated, can therefore place class boundaries only on a 16-px grid, or blur them by bilinear interpolation.

We train a **modality-aware feature upsampler** for frozen TerraMind-base:
- AnyUp's architecture, with separate Sentinel-2 and Sentinel-1 input layers;
- trained without labels on TerraMesh tiles, with the encoder's own features as targets;
- evaluated on nine segmentation datasets and one regression dataset (biomass). The segmentation datasets cover flood mapping from optical and radar data, burn scars, marine pollution, field boundaries, crop types and parcels, and clouds and shadows. Four of them, from GEO-Bench-2, were added after our first results, with the comparisons fixed before any number was seen.

We lead with **boundary F1 (BF1)** and report mIoU, the pixel F-score and the regression errors alongside.

**Results** (test; linear heads; 3 seeds; 95% paired-bootstrap intervals):
- **BF1 rises over bilinear upsampling on every dataset**, by +4 to +37 points. On six of the eight datasets scored with BF1, ours exceeds a perfect patch-level prediction, which no upsampling-free model can beat. On flood mapping it reaches 66.3 BF1, where a perfect patch-level prediction reaches 22.5.
- **A fixed in advance test confirms this.** On the four GEO-Bench-2 datasets, the gains over bilinear are +10.4 to +26.8, all significant.
- **But ours is the best feature upsampler only on Sen1Floods11 flood mapping.** It ties the best alternative on two settings and trails on six, by 0.5 to 8.1 BF1:
  - JAFAR, retrained for the same encoder, leads on field boundaries, crop parcels and cashew plantations (3 to 6 BF1);
  - joint bilateral upsampling leads on radar flood mapping (8 BF1);
  - Upsample Anything ties ours on two datasets, at the cost of an optimisation per image.
- **The sharpness comes from the guidance image:** with another chip's image, BF1 falls by 5 to 35 points, to about the bilinear level on five of seven datasets.
- **mIoU gains are small:** +0.3 to +3.5.
- **Biomass:** RMSE falls by 6.2 Mg/ha.

**Two reference points.** Raw input bands with a small convolutional head lead or tie on most datasets. A full UPerNet decoder draws sharper boundaries than any linear head; our features add at most about 1 BF1 to it, and cost 6 BF1 on clouds.

**Recommendation:** EO feature-upsampling work should report boundary metrics, a no-upsampling floor, a raw-band baseline, strong image-guided baselines and a decoder reference.

## 1. Introduction

**Frozen EO encoders are evaluated with light heads.** Geospatial foundation models such as TerraMind are increasingly used frozen. Benchmarks such as PANGAEA and GEO-Bench probe them with light heads or train a full decoder. For dense tasks, the 14×14 patch features of a 224-px window must be brought to 224×224, usually by bilinear interpolation.

**Feature upsamplers from computer vision.** Task-agnostic feature upsamplers (FeatUp, JAFAR, LoftUp, UPLiFT, AnyUp, NAF, Upsample Anything) use the full-resolution image to place feature boundaries. They were built for RGB images and natural-image encoders.

**Why boundaries.** Mapping products are judged at their boundaries: flood extents, burn perimeters, field and parcel edges, cloud and shadow outlines. mIoU barely registers them, because boundary pixels are a small share of all pixels. In our first experiments, released upsamplers differed by less than 0.5 mIoU but by 11 BF1 points.

We ask three questions:
1. **Floor and ceiling.** How sharp can boundaries be without upsampling, and how much does a learned upsampler add?
2. **Learned and modality-aware.** Does an upsampler trained for the EO encoder, guided by all Sentinel-2 bands and Sentinel-1, beat other options for boundary quality? We compare literature upsamplers retrained for the same encoder, released ones, classical filters and raw-band concatenation.
3. **Trustworthiness.** Does the gain come from the image? Does it hold on datasets added after the method was fixed, with fixed in advance comparisons? What does it cost in classification, and in regression? How does it compare with a full decoder?

**Contributions.**
1. **An evaluation protocol for feature upsampling on frozen EO encoders**, led by BF1:
   - a no-upsampling floor and a perfect-patch-label ceiling;
   - boundary precision and recall;
   - a guidance control;
   - paired bootstrap intervals over chips;
   - a regression task.
2. **A modality-aware AnyUp variant for TerraMind-base**, trained without labels with a crop-magnification objective that matches what the encoder's features support.
3. **A test evaluation** on nine segmentation datasets and one regression dataset. Ours is compared against 13 alternatives and a UPerNet reference, including a fixed in advance test on four GEO-Bench-2 datasets. The results show where the upsampler helps and where simpler or other learned methods do as well or better.

## 2. Related work (to be expanded)

- **Feature upsampling:**
  - trained: FeatUp (JBU variant), JAFAR, LoftUp, UPLiFT, AnyUp;
  - other: NAF (neighbourhood attention), Upsample Anything (test-time kernel fitting);
  - classical: joint bilateral upsampling, the guided filter.
- **Boundary metrics:** boundary F1 in contour evaluation; Boundary IoU.
- **EO foundation models and benchmarks:** TerraMind (TerraMesh pretraining), PANGAEA (datasets, UPerNet protocol), GEO-Bench and GEO-Bench-2.

## 3. Setup

**Encoder.** Frozen TerraMind-base v1 (768-d, 16-px patches, 12 blocks).
- Sentinel-1 and Sentinel-2 tokens are merged by mean.
- Inputs are standardized with the pretraining statistics.

**Tasks:**

| Task | Labels | Inputs | Chips val / test |
| --- | --- | --- | --- |
| Sen1Floods11 (flood mapping) | water, 2 classes | S1, S2, S1+S2 | 89 / 90 |
| HLS Burn Scars | burn scar, 2 classes, 30 m | S2 | 54 / 264 |
| MADOS (marine pollution) | 15 classes | S2 | 642 / 728 |
| GEO-Bench m-cashew-plant | 5 classes | S2 | 400 / 50 |
| GEO-Bench m-SA-crop-type | 9 classes | S2 | 1,000 / 1,000 |
| *GEO-Bench-2, fixed in advance (§6.4):* | | | |
| Fields of The World (FTW) | background, field, field boundary | S2 (RGB + NIR) | 1,000 / 2,000 |
| Kuro Siwo (flood mapping, radar) | no water, permanent water, flood | S1 | 1,000 / 2,000 |
| CloudSEN12 | clear, thick cloud, thin cloud, cloud shadow | S2 (12 bands) | 535 / 975 |
| PASTIS (crop parcels) | background + 18 crop types | S2 (10 bands), 128-px chips | 482 / 496 |
| BioMassters (biomass, regression) | Mg/ha per pixel | S1, S2, S1+S2 | 869 / 2,773 |

- **MADOS** labels have too few class boundaries for BF1 (452 boundary pixels in the test split), so it is scored with mIoU only.
- **GEO-Bench-2 datasets** use GEO-Bench-2's splits and one image per chip, chosen by label-free rules:
  - FTW: of its two dates, the one with the lower median blue reflectance (a cloud proxy);
  - PASTIS: the June–August date with at least 99% valid pixels and the lowest median blue;
  - Kuro Siwo: the post-flood image.

**Protocol.**
- **Windows:** fixed 224×224; overlapping windows are averaged at evaluation. Window offsets are multiples of 16 px, so patch grids of overlapping windows coincide.
  - PASTIS runs at its native 128 px (an 8×8 patch grid; TerraMind interpolates its position encodings). Padding would add a false edge at every chip border.
  - On GEO-Bench-2, heads train on one window per training chip.
- **Heads:** every method except the decoder reference uses the same linear head, trained on its features at 2,048 sampled pixels per window. AdamW, lr 1e-4, 80 epochs, 3 seeds.
- **Selection:** all choices are made on validation; test is scored once.
- **Statistics:** gains come from a paired bootstrap over chips (1,000 resamples, seeds averaged), with 95% intervals.

**Metrics.**
- **BF1 at 1 px** (2 px in the supplement).
  - A boundary pixel has a 4-neighbour of a different label.
  - Precision is the share of predicted boundary pixels within 1 px of a true one; recall is the reverse.
  - BF1 is class-blind: a boundary between any two classes counts.
- **mIoU, and mF1** (the per-class pixel F-score, averaged).
- **Regression:** RMSE, MAE, bias, R², and RMSE per biomass quintile.

All metrics are pooled over the chips of a split.

**Framing, stated up front.**
- **BF1 was a co-metric from the start.** It has been reported in every table since before any training (fixed in advance).
- **Selection used other metrics.** Our first success criteria and the model selection used mIoU and RMSE, so on the first six datasets, leading with BF1 is a framing chosen after the test. Because BF1 played no part in selection, those BF1 results carry no selection bias.
- **The four GEO-Bench-2 datasets are a confirmatory test.** They were added afterwards, with the frozen model. Before any number was seen, we fixed BF1 as the primary metric, the comparisons (ours vs bilinear, vs no upsampling, vs the best fixed method chosen on validation, vs JAFAR) and our expectations.

**Alternatives** (all with the same linear head):

| Group | Methods |
| --- | --- |
| Floor | no upsampling (nearest neighbour), bilinear |
| Classical filters (settings tuned on validation) | guided filter, joint bilateral upsampling |
| Released upsamplers (RGB guidance) | AnyUp (two weight files), NAF, Upsample Anything |
| Literature upsamplers retrained for TerraMind-base | JAFAR, FeatUp, UPLiFT (authors' code and defaults, capped at our training time) |
| Raw bands | bilinear features + the standardized raw bands, with a linear head and with a small conv head |

RGB-guided methods cannot run on radar-only inputs (Sen1Floods11 S1, Kuro Siwo). NAF cannot run on 128-px chips: its attention window is 144 px.

**Decoder reference.** TerraMind-base + UPerNet, trained in PANGAEA, alone and with our features joined before its classifier. On the first six datasets it was trained with 3 seeds and also with the raw bands joined; on GEO-Bench-2 with 1 seed.

## 4. Diagnostics: what the encoder's features support

**Training targets need consistency.** An upsampler trained with the encoder's own features as targets needs those features to be consistent under the training transformation.
- **Magnified crops (S2): consistent.** TerraMind-base describes a 2× magnified S2 crop almost as consistently as DINOv2 describes natural images: normalized consistency 0.63 vs 0.79.
- **Magnified crops (S1): not consistent** (−1.0).
- **Sub-patch shifts change the features substantially:** a half-patch shift causes 67% of the change of a full-patch shift.

This motivated a crop-magnification objective. It also predicts the weakness on S1-only inputs (§6.1).

**The patch-level ceiling for boundaries** is computed from labels only: every 16-px patch gets its true majority label, with no upsampling. A model without sub-patch information cannot exceed it, however well it classifies.

| Task | Perfect-patch BF1 | Task | Perfect-patch BF1 |
| --- | --- | --- | --- |
| Flood mapping (Sen1Floods11) | 22.5 | Fields of The World | 23.0 |
| Burn scars | 33.9 | Kuro Siwo | 28.4 |
| Cashew | 34.8 | CloudSEN12 | 33.6 |
| SA-crop | 26.9 | PASTIS | 35.4 |

## 5. Method

**Architecture.** AnyUp's architecture (guidance encoder, feature unification, window cross-attention over at most 5×5 patches, RoPE), with one change to the input layer:
- **two input layers:** 1×1 convolutions without bias, one over the 12 Sentinel-2 L2A bands and one over Sentinel-1 VV/VH;
- **validity averaging:** their outputs are averaged per pixel over the modalities that are valid there (no cloud, data present);
- **missing bands are zero.** During training, the S2 bands are randomly reduced to an evaluation dataset's band set, so the layer handles 4 to 13 bands.
- **Output:** one 768-d vector per pixel, a weighted average of patch vectors.

**Training.**
- **Data:** 50,000 TerraMesh SSL4EO-S12 tiles, balanced by land cover. Tiles within 5 km of a Sen1Floods11 or HLS Burn Scars chip are excluded. MADOS and BioMassters are not georeferenced, and the GEO-Bench and GEO-Bench-2 datasets were added after training, so their overlap with the training tiles was not checked.
- **Objective:** crop magnification. The 28×28 output over a 112×112 crop must match TerraMind-base's features of that crop magnified 2×, plus AnyUp's consistency terms. The loss is cosine + min-max MSE.
- **Optimization:** AdamW, lr 2e-4, batch 4, 60k steps (200 min on one H100). Initialized from AnyUp's released weights.

**Selection (validation).**
- **AnyUp initialization** beat random initialization (step-2.5 score 1.94 vs 1.71, difference significant).
- **Objective:** the crop-magnification objective was chosen in a pilot on TerraMind-tiny, where it clearly beat a shifted-window objective.
- **Multispectral input:** a model with an RGB-only input layer loses 10.0 BF1 and 2.3 mIoU on flood mapping (validation, significant). This supports the modality-aware design.

## 6. Results (test)

### 6.1 Boundary quality with a linear head

| Task | No upsampling | Perfect patch labels | Bilinear | Best alternative | **Ours** | Ours vs bilinear | Ours vs best alternative |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Flood mapping, S2 | 20.7 | 22.5 | 29.7 | 59.3 (JAFAR) | **66.3** | +36.6\* [31.7, 40.3] | +7.0\* [4.6, 9.6] |
| Flood mapping, S1+S2 | 20.2 | 22.5 | 29.0 | 59.1 (raw bands) | **61.9** | +32.9\* [27.9, 36.7] | +2.8\* [1.0, 4.7] |
| Flood mapping, S1 | 15.1 | 22.5 | 20.7 | 44.8 (JBU) | 44.6 | +24.0\* [19.4, 27.9] | −0.2 n.s. |
| Burn scars | 15.1 | 33.9 | 16.0 | 25.2 (AnyUp) | 25.1 | +9.1\* [7.4, 10.7] | −0.2 n.s. |
| Cashew plantations | 29.4 | 34.8 | 34.5 | 70.0 (JAFAR) | 66.5 | +32.0\* [31.5, 32.6] | −3.5\* [−4.0, −3.0] |
| Crop types (SA) | 10.2 | 26.9 | 12.1 | 17.3 (guided filter) | 16.2 | +4.1\* [3.8, 4.5] | −1.1\* [−1.4, −0.8] |
| Fields of The World | 15.3 | 23.0 | 15.6 | 36.1 (JAFAR) | 32.8 | +17.2\* [16.8, 17.7] | −3.3\* [−3.7, −2.8] |
| Kuro Siwo (S1) | 15.2 | 28.4 | 19.6 | 43.3 (JBU) | 35.2 | +15.6\* [14.1, 17.1] | −8.1\* [−9.1, −7.2] |
| CloudSEN12 | 23.4 | 33.6 | 30.3 | 41.1 (AnyUp) | 40.7 | +10.4\* [9.7, 11.0] | −0.5\* [−0.9, −0.1] |
| PASTIS | 28.1 | 35.4 | 32.5 | 65.2 (JAFAR) | 59.2 | +26.8\* [26.2, 27.4] | −6.0\* [−6.6, −5.3] |

(BF1 at 1 px. "Best alternative": the best linear-head method other than ours. Raw bands with a conv head are reported separately below.)

**What it shows:**
- **Ours always beats bilinear and the no-upsampling floor.** It exceeds the perfect-patch ceiling on every dataset except burn scars and SA-crop. So it places boundaries inside patches.
- **Flood mapping (Sen1Floods11) is the one dataset where ours is the best linear-head method.** Its BF1 there is three times the perfect-patch ceiling.
- **Elsewhere, another image-guided method matches or beats it:**
  - **JAFAR** on field boundaries, cashew and crop parcels (3 to 6 BF1);
  - **joint bilateral upsampling** on radar flood mapping (Kuro Siwo, 8 BF1);
  - small deficits to AnyUp (burn scars −0.2 n.s., CloudSEN12 −0.5\*) and ties with Upsample Anything (FTW −0.1, PASTIS −0.7, both n.s.). Upsample Anything fits kernels per image, about 2 GPU-seconds per 224-px window on an H100; ours is a single forward pass.
- **Cashew:** JAFAR and Upsample Anything draw slightly sharper boundaries, but classify worse (ours +5.1\* and +7.1\* mIoU).
- **Fields of The World:** no linear head predicts the thin field-boundary class (its IoU is at most 0.3 for every linear head, and 3.5–4.7 for UPerNet). The BF1 there measures the edges between fields and background.

**Classification, mIoU / mF1, ours vs bilinear:**

| Task | Bilinear | Ours |
| --- | --- | --- |
| Flood mapping S2 | 84.9 / 91.4 | 88.4 / 93.6 (+3.5\* mIoU) |
| Flood mapping S1+S2 | 84.4 / 91.1 | 87.2 / 92.9 (+2.8\*) |
| Burn scars | 77.9 / 86.4 | 78.2 / 86.6 (+0.3\*) |
| Cashew | 30.7 / 44.7 | 34.2 / 48.3 (+3.4\*) |
| Crop types | 36.9 / 52.1 | 38.5 / 53.7 (+1.6\*) |
| Marine pollution (MADOS) | 70.3 / 79.1 | 72.3 / 80.6 (+2.0\*) |
| Fields of The World | 47.7 / 55.4 | 48.8 / 56.3 (+1.1\*) |
| Kuro Siwo | 56.1 / 67.5 | 57.3 / 68.6 (+1.2\*) |
| CloudSEN12 | 67.5 / 79.2 | 67.9 / 79.6 (+0.5\*) |
| PASTIS | 23.7 / 34.8 | 26.7 / 38.3 (+3.0\*) |

- **MADOS:** ours ties the best released upsampler and beats JAFAR (+2.4\*).
- **mF1** moves with mIoU (per class, F1 = 2·IoU/(1+IoU)).
- **Best mIoU:** among linear heads on features (raw bands excluded), ours has the best mIoU on FTW and PASTIS. Joint bilateral upsampling has it on Kuro Siwo, FeatUp and AnyUp on CloudSEN12.

**Raw bands with a small conv head** (two 3×3 convolutions):
- **Ahead of every linear-head method** on:
  - flood mapping (79.8 BF1, 91.5 mIoU) and cashew (73.4, 57.3);
  - Kuro Siwo (43.8 BF1, 8.6 ahead of ours), CloudSEN12 (42.6, +1.9) and FTW (34.0, +1.2).
- **Tie with ours** on PASTIS BF1 (59.2), while far ahead in mIoU (33.2 vs 26.7).
- **Behind ours** on burn scars (−2.1 BF1) and crop types (−3.2).

For spectrally defined classes such as water, a few raw pixels with spatial context go a long way.

### 6.2 Where the gain comes from

**The guidance image.** With another chip's image, the same model's BF1 falls:

| Task | Ours | With another chip's image | Bilinear |
| --- | --- | --- | --- |
| Flood mapping | 66.3 | 30.9 | 29.7 |
| Cashew | 66.5 | 47.1 | 34.5 |
| Burn scars | 25.1 | 17.9 | 16.0 |
| Crop types | 16.2 | 11.6 | 12.1 |
| Fields of The World | 32.8 | 16.4 | 15.6 |
| CloudSEN12 | 40.7 | 30.4 | 30.3 |
| PASTIS | 59.2 | 41.2 | 32.5 |

mIoU falls below bilinear on every dataset except crop types (37.0 vs 36.9; e.g. PASTIS 19.6 vs 23.7), and biomass RMSE rises by 10.3.

**Recall, and precision where it works.** Boundary precision and recall at 1 px, bilinear → ours:

| Task | Precision | Recall |
| --- | --- | --- |
| Flood mapping S2 | 62.4 → 72.8 | 19.5 → 60.9 |
| Cashew | 55.4 → 58.1 | 25.0 → 77.5 |
| Burn scars | 18.6 → 17.5 | 14.1 → 44.2 |
| Crop types | 8.1 → 9.4 | 23.9 → 57.1 |
| Fields of The World | 30.9 → 45.3 | 10.4 → 25.7 |
| Kuro Siwo | 31.8 → 37.7 | 14.2 → 33.0 |
| CloudSEN12 | 34.8 → 32.0 | 26.8 → 55.7 |
| PASTIS | 50.8 → 62.2 | 23.9 → 56.5 |

- **Recall rises on every task,** two- to threefold.
- **Precision rises on six of eight,** but stays at 17% and 9% on burn scars and crop types, where most added edges are not in the labels. On CloudSEN12 it falls slightly (34.8 → 32.0). That is the upsampler's main failure mode there. Two factors contribute:
  - a fine speckle in its features;
  - coarse or incomplete labels: burn scars are labelled at 30 m, and 42% of crop-type pixels are unlabelled.
- **PASTIS shows this is not a property of crop labels in general:** with complete parcel labels, precision rises to 62%.
- **The leading methods trade differently.** JAFAR finds more boundaries but places more false ones: on PASTIS, recall 75.6 and precision 57.3; on CloudSEN12, 61.3 and 29.2. Joint bilateral upsampling is the most precise image-guided method (Kuro Siwo: 46.8 precision, 40.3 recall).

### 6.3 Regression: biomass

| Subset | Bilinear: RMSE / R² | JAFAR | Raw bands (linear) | **Ours** | Ours vs bilinear |
| --- | --- | --- | --- | --- | --- |
| S2 | 54.95 / 0.44 | 48.73 / 0.56 | 49.46 / 0.55 | **48.76 / 0.56** | −6.19\* [−6.32, −6.06] |
| S1+S2 | 53.68 / 0.46 | 47.61 / 0.58 | 48.11 / 0.57 | 47.86 / 0.57 | −5.82\* [−5.93, −5.71] |
| S1 | 58.15 / 0.37 | — | 56.86 / 0.40 | 57.44 / 0.39 | −0.72\* |

- **Bias:** below 0.2 Mg/ha in absolute value for ours.
- **JAFAR:** ties on S2 and is better by 0.25\* on S1+S2.
- **Where the gain lies:** in the lowest biomass quintiles (S2: q1 36.9 → 25.5, q2 45.6 → 36.7). Ours is slightly worse than bilinear in the fourth quintile (35.1 vs 33.7).
- **Raw bands with a conv head:** 42.1 RMSE (S2), well ahead of every linear-head method.

### 6.4 Confirmatory test on four GEO-Bench-2 datasets

Sections 6.1–6.3 use the datasets on which we first developed the method and chose boundary F1 as the lead metric. This section is a cleaner check: the four datasets were added later, and before running them we wrote down the metric, the four comparisons and our predictions (a "pre-registration"). This prevents choosing favourable comparisons after seeing the results. The method, protocol and metrics are the same as in 6.1.

The four datasets were chosen for being widely used:
- Fields of The World, the most direct boundary task;
- Kuro Siwo, a second, radar-only flood dataset;
- CloudSEN12, with sharp cloud-shadow edges;
- PASTIS, with dense parcel edges.

The frozen model was applied unchanged. Comparisons and expectations were written down before any number was seen. Validation came first; test was then scored once.

**Comparisons fixed in advance, BF1 (1 px), test:**

| Task | vs bilinear | vs no upsampling | vs best fixed method (chosen on validation) | vs JAFAR |
| --- | --- | --- | --- | --- |
| FTW | +17.2\* | +17.5\* | −0.1 n.s. (Upsample Anything) | −3.3\* |
| Kuro Siwo | +15.6\* | +20.0\* | −8.1\* (JBU) | — (radar) |
| CloudSEN12 | +10.4\* | +17.3\* | −0.5\* (AnyUp) | +1.1\* [0.6, 1.6] |
| PASTIS | +26.8\* | +31.1\* | −0.7 n.s. (Upsample Anything) | −6.0\* |

**Against our predictions (written before the run):**
- **Large gains over bilinear on FTW and Kuro Siwo:** met.
- **Smaller gains with false edges on PASTIS, as on SA-crop:** wrong. PASTIS gave the largest gain, with the highest precision.
- **A tie with joint bilateral upsampling on Kuro Siwo, as on Sen1Floods11 S1:** wrong. Ours is 8.1 BF1 behind.

**Validation → test.** Every verdict keeps its sign; one gains significance (CloudSEN12 vs AnyUp: −0.6 n.s. → −0.5\*). On Kuro Siwo, the gain over bilinear grows from +8.6 to +15.6. Its test split covers other flood events, with three times the share of flood pixels (4.5% vs 1.5%).

### 6.5 Literature upsamplers retrained for TerraMind-base

JAFAR, FeatUp and UPLiFT were trained with their authors' code and defaults on our tiles, capped at our training time. JAFAR and UPLiFT completed their default lengths; FeatUp reached 12% of its default length.
- **JAFAR** is the strongest alternative overall. It is best on FTW, PASTIS and cashew boundaries, and second on flood mapping.
- **FeatUp and UPLiFT** barely sharpen boundaries. On flood mapping they reach 28.9 and 27.2 BF1 against bilinear's 29.7; on FTW, CloudSEN12 and PASTIS they stay within 4 BF1 of bilinear.
- **Ours vs JAFAR:**
  - better on flood mapping (+7.0\*), burn scars (+8.1\*), crop types (+2.2\*) and CloudSEN12 (+1.1\*);
  - worse on cashew (−3.5\*), FTW (−3.3\*) and PASTIS (−6.0\*).

### 6.6 Reference: a full decoder

We trained TerraMind-base + UPerNet as a reference, alone and with our 224×224 features concatenated to its last feature map before its classifier. On the first six datasets we also trained it with the raw bands concatenated, with 3 seeds; on GEO-Bench-2, 1 seed.

| Task | UPerNet: BF1 / mIoU | + ours: BF1; mIoU vs UPerNet |
| --- | --- | --- |
| Flood mapping S2 | 72.3 / 90.1 | +1.2\* [0.3, 1.8]; +0.4\* |
| Flood mapping S1+S2 | 71.3 / 90.1 | +1.2\*; +0.1 n.s. |
| Burn scars | 41.4 / 84.7 | −1.3\* [−2.6, −0.2]; 0.0 n.s. |
| Cashew | 96.6 / 87.2 | +0.25\*; +0.16\* |
| Crop types | 20.9 / 40.1 | −0.4\*; 0.0 n.s. |
| Marine pollution (mIoU) | 71.2 | +0.7 n.s. |
| Biomass S1+S2 (RMSE) | 40.71 | −0.59\* |
| Fields of The World (1 seed) | 50.0 / 55.2 | +1.1\*; +0.4\* |
| Kuro Siwo (1 seed) | 44.6 / 58.5 | −0.4 n.s.; +0.3 n.s. |
| CloudSEN12 (1 seed) | 49.4 / 70.8 | −6.2\*; −0.1 n.s. |
| PASTIS (1 seed) | 63.7 / 33.2 | +0.8\*; +0.1 n.s. |

- **The decoder draws sharper boundaries than ours on every dataset,** and than any linear head except JAFAR on PASTIS (65.2 vs 63.7). For example, flood mapping 72.3 vs 66.3 for ours, cashew 96.6 vs 66.5, FTW 50.0 vs 32.8.
- **Our features add at most about 1 BF1 to it.** They hurt boundaries where our edges are imprecise: CloudSEN12 −6.2, as boundary precision falls from 52% to 39%.
- **Raw bands add almost nothing to UPerNet.**
- **The upsampler's value is for frozen-feature evaluation with light heads,** not as a decoder add-on.

## 7. Discussion and limitations

**What the upsampler buys.** For linear evaluation of a frozen EO encoder:
- boundaries move from the patch grid to the pixel grid: BF1 above the perfect-patch ceiling on six of eight datasets;
- boundary recall doubles or triples on every task;
- the gain holds on four datasets added after the method was fixed;
- regression error falls by 11%;
- the gain depends on the actual image and on multispectral guidance.

**Where it falls short:**
- **It is not the best image-guided method in general.** It leads only on Sen1Floods11. JAFAR (retrained for the same encoder) is ahead by 3 to 6 BF1 on field and parcel boundaries. Joint bilateral upsampling is ahead by 8 BF1 on Kuro Siwo radar. One possible reading, not tested: ours helps most where boundaries are spectral (water, visible in SWIR and NIR), less where they are visible in RGB texture.
- false edges on burn scars and crop types;
- raw bands with a conv head lead or tie on most datasets;
- a full decoder leads ours everywhere except marine pollution;
- S1-only inputs gain least, as the diagnostics predict.

**Limitations:**
- one encoder (TerraMind-base; a TerraMind-tiny pilot showed the same pattern);
- BF1 was not the selection criterion; only the GEO-Bench-2 comparisons were fixed in advance;
- MADOS has no BF1; on FTW, no linear head predicts the field-boundary class;
- the cashew test split has only 50 chips;
- the GEO-Bench-2 datasets use one image per chip, chosen by a label-free rule, rather than their time series;
- FeatUp is under-trained under the compute cap; NAF cannot run on 128-px chips;
- the upsamplers are single training runs. Heads have 3 seeds; the decoders have 3 seeds on the first six datasets and 1 on GEO-Bench-2;
- only one way of joining features into UPerNet was tested.

**Recommendations for EO feature-upsampling work:**
1. Report boundary F1 with precision and recall, not only mIoU.
2. Report a no-upsampling floor, the perfect-patch-label ceiling and a guidance control.
3. Compare against strong image-guided baselines, including classical joint bilateral upsampling and a learned upsampler retrained for the same encoder.
4. Report raw-band concatenation with a linear and a small conv head, and a decoder reference.

## 8. Future work

1. **Transfer across EO encoders: THOR, Prithvi and DOFA.**
   - **Within-encoder:** train the upsampler on each encoder and test it on the same encoder.
   - **Cross-encoder:** apply each trained upsampler, frozen and with no new parameters, to the other encoders.
2. **A universal EO upsampler.**
   - One model trained on several EO backbones and conditioned on ground-sampling distance.
   - It should work for any EO backbone, including ones it never saw.
3. **Fewer false edges:** a training signal that suppresses edges the encoder's features do not support.
4. **Understanding where JAFAR leads:** which of its components (architecture, objective, RGB guidance) account for its lead on field and parcel boundaries.

## 9. Reproducibility

- **Records:** code, configs, run records (git commit, seed, checksums, timings) and per-chip counts for every number are in this repository.
- **Frozen upsampler:** checksum in `results/step_2_8_freeze_base.json`.
- **Compute (H100, billed as whole 4-GPU nodes):**
  - 47.8 GPU-h for the GEO-Bench-2 evaluation (Part 2d);
  - 32.8 GPU-h for the TerraMind-base boundary evaluation (Part 2c);
  - 87.5 GPU-h for the TerraMind-base training and the earlier evaluations (Part 2b);
  - 32.6 GPU-h for the TerraMind-tiny pilot.
- **Upstream issues** documented with our fixes: PANGAEA (`patches/`), TerraMesh metadata (D32), released-upsampler loading.
