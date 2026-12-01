# Sharper boundaries from frozen Earth-observation foundation models with a modality-aware feature upsampler

*Draft, 2026-12-01: rewritten for TerraMind-base and a boundary-F1 framing (D51). Numbers come from `results/base_report/` (`scripts/base_report_summary.py`). The full record is [docs/report/base_boundary_report.md](../report/base_boundary_report.md); decisions are in `docs/decisions.md` (D1–D51). The previous TerraMind-tiny draft is in git history (commit 9db25e5).*

## Abstract

Frozen Earth-observation (EO) foundation models describe each 16×16-pixel patch with one feature vector. A linear probe on those features, the usual way such models are evaluated, can therefore place class boundaries only on a 16-px grid, or blur them by bilinear interpolation.

We train a **modality-aware feature upsampler** for frozen TerraMind-base:
- AnyUp's architecture, with separate Sentinel-2 and Sentinel-1 input layers;
- trained without labels on TerraMesh tiles, with the encoder's own features as targets;
- evaluated on five segmentation datasets (flood mapping, burn scars, marine pollution, two GEO-Bench crop datasets) and one regression dataset (biomass).

We lead with **boundary F1 (BF1)** and report mIoU, the pixel F-score and the regression errors alongside.

**Results** (test; linear heads; 3 seeds; 95% paired-bootstrap intervals):
- **BF1 rises over bilinear upsampling on every task,** by up to +36.6 [31.7, 40.3] on flood mapping, where BF1 reaches 66.3. A perfect patch-level prediction reaches only 22.5 there.
- **On flood mapping it beats every alternative:** literature upsamplers retrained for the same encoder (JAFAR, FeatUp, UPLiFT), released natural-image upsamplers and classical edge-aware filters.
- **Elsewhere it ties or trails slightly.** It ties the best alternative on burn scars, and is 2–4 BF1 behind on cashew plantations (while 5–7 mIoU ahead) and 1 BF1 behind on crop types.
- **The sharpness comes from the guidance image:** with another chip's image, flood-mapping BF1 falls to the bilinear level.
- **Its main failure is false edges** on burn scars and crop types.
- **Biomass:** RMSE falls by 6.2 Mg/ha.

**Two reference points.** Raw input bands with a small convolutional head remain ahead on flood mapping and cashew. A full UPerNet decoder draws sharper boundaries than any linear head, and our features add only about 1 BF1 to it.

**Recommendation:** EO feature-upsampling work should report boundary metrics, a no-upsampling floor, a raw-band baseline and a decoder reference.

## 1. Introduction

**Frozen EO encoders are evaluated with light heads.** Geospatial foundation models such as TerraMind are increasingly used frozen. Benchmarks such as PANGAEA probe them with light heads or train a full decoder. For dense tasks, the 14×14 patch features of a 224-px window must be brought to 224×224, usually by bilinear interpolation.

**Feature upsamplers from computer vision.** Task-agnostic feature upsamplers (FeatUp, JAFAR, LoftUp, UPLiFT, AnyUp, NAF, Upsample Anything) use the full-resolution image to place feature boundaries. They were built for RGB images and natural-image encoders.

**Why boundaries.** Mapping products are judged at their boundaries: flood extents, burn perimeters, field and plantation edges. mIoU barely registers them, because boundary pixels are a small share of all pixels. In our first experiments, released upsamplers differed by less than 0.5 mIoU but by 11 BF1 points.

We ask three questions:
1. **Floor and ceiling.** How sharp can boundaries be without upsampling, and how much does a learned upsampler add?
2. **Learned and modality-aware.** Does an upsampler trained for the EO encoder, guided by all Sentinel-2 bands and Sentinel-1, beat other options for boundary quality? We compare literature upsamplers retrained for the same encoder, released ones, classical filters and raw-band concatenation.
3. **Trustworthiness.** Does the gain come from the image? What does it cost in classification, and in regression? How does it compare with a full decoder?

**Contributions.**
1. **An evaluation protocol for feature upsampling on frozen EO encoders**, led by BF1:
   - a no-upsampling floor and a perfect-patch-label ceiling;
   - boundary precision and recall;
   - a guidance control;
   - paired bootstrap intervals over chips;
   - a regression task.
2. **A modality-aware AnyUp variant for TerraMind-base**, trained without labels with a crop-magnification objective that matches what the encoder's features support.
3. **A test evaluation** against 13 alternatives and a UPerNet reference on five segmentation datasets and one regression dataset, with results that also show where the upsampler does not help.

## 2. Related work (to be expanded)

- **Feature upsampling:**
  - trained: FeatUp (JBU variant), JAFAR, LoftUp, UPLiFT, AnyUp;
  - other: NAF (neighbourhood attention), Upsample Anything (test-time kernel fitting);
  - classical: joint bilateral upsampling, the guided filter.
- **Boundary metrics:** boundary F1 in contour evaluation; Boundary IoU.
- **EO foundation models and benchmarks:** TerraMind (TerraMesh pretraining), PANGAEA (datasets, UPerNet protocol), GEO-Bench.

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
| BioMassters (biomass, regression) | Mg/ha per pixel | S1, S2, S1+S2 | 869 / 2,773 |

MADOS labels have too few class boundaries for BF1 (452 boundary pixels in the test split), so it is scored with mIoU only.

**Protocol.**
- **Windows:** fixed 224×224; overlapping windows are averaged at evaluation. Window offsets are multiples of 16 px, so patch grids of overlapping windows coincide.
- **Heads:** every method except the decoder reference uses the same linear head, trained on its features at 2,048 sampled pixels per window. AdamW, lr 1e-4, 80 epochs, 3 seeds.
- **Selection:** all choices are made on validation; test is scored once.
- **Statistics:** gains come from a paired bootstrap over chips (1,000 resamples, seeds averaged), with 95% intervals.

**Metrics.**
- **BF1 at 1 px** (2 px in the supplement).
  - A boundary pixel has a 4-neighbour of a different label.
  - Precision is the share of predicted boundary pixels within 1 px of a true one; recall is the reverse.
- **mIoU, and mF1** (the per-class pixel F-score, averaged).
- **Regression:** RMSE, MAE, bias, R², and RMSE per biomass quintile.

All metrics are pooled over the chips of a split.

**Framing, stated up front.** BF1 has been reported in every table since before any training (it was a pre-registered co-metric). But our pre-registered success criteria and the model selection used mIoU and RMSE. Leading with BF1 is therefore a framing chosen after the test. Because BF1 played no part in selection, the BF1 results carry no selection bias.

**Alternatives** (all with the same linear head):

| Group | Methods |
| --- | --- |
| Floor | no upsampling (nearest neighbour), bilinear |
| Classical filters (settings tuned on validation) | guided filter, joint bilateral upsampling |
| Released upsamplers (RGB guidance) | AnyUp (two weight files), NAF, Upsample Anything |
| Literature upsamplers retrained for TerraMind-base | JAFAR, FeatUp, UPLiFT (authors' code and defaults, capped at our training time) |
| Raw bands | bilinear features + the standardized raw bands, with a linear head and with a small conv head |

**Decoder reference.** TerraMind-base + UPerNet, trained in PANGAEA (3 seeds), alone and with our features or the raw bands joined before its classifier.

## 4. Diagnostics: what the encoder's features support

**Training targets need consistency.** An upsampler trained with the encoder's own features as targets needs those features to be consistent under the training transformation.
- **Magnified crops (S2): consistent.** TerraMind-base describes a 2× magnified S2 crop almost as consistently as DINOv2 describes natural images: normalized consistency 0.63 vs 0.79.
- **Magnified crops (S1): not consistent** (−1.0).
- **Sub-patch shifts change the features substantially:** a half-patch shift causes 67% of the change of a full-patch shift.

This motivated a crop-magnification objective. It also predicts the weakness on S1-only inputs (§6.1).

**The patch-level ceiling for boundaries** is computed from labels only: every 16-px patch gets its true majority label, with no upsampling.
- Its BF1 is 22.5 on flood mapping, 33.9 on burn scars, 34.8 on cashew and 26.9 on SA-crop.
- A model without sub-patch information cannot exceed these, however well it classifies.

## 5. Method

**Architecture.** AnyUp's architecture (guidance encoder, feature unification, window cross-attention over at most 5×5 patches, RoPE), with one change to the input layer:
- **two input layers:** 1×1 convolutions without bias, one over the 12 Sentinel-2 L2A bands and one over Sentinel-1 VV/VH;
- **validity averaging:** their outputs are averaged per pixel over the modalities that are valid there (no cloud, data present);
- **missing bands are zero.** During training, the S2 bands are randomly reduced to an evaluation dataset's band set, so the layer handles 4 to 13 bands.
- **Output:** one 768-d vector per pixel, a weighted average of patch vectors.

**Training.**
- **Data:** 50,000 TerraMesh SSL4EO-S12 tiles, balanced by land cover. Tiles within 5 km of an evaluation chip are excluded.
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

(BF1 at 1 px. "Best alternative": the best linear-head method other than ours. Raw bands with a conv head are reported separately below.)

**What it shows:**
- **Flood mapping:** the upsampler places boundaries inside patches. Its BF1 is three times the perfect-patch ceiling, and it is the best linear-head method.
- **Cashew:** JAFAR and Upsample Anything draw slightly sharper boundaries, but classify worse (ours +5.1\* and +7.1\* mIoU).
- **Burn scars and crop types:** ours ties or trails slightly, and stays below the patch-level ceiling.

**Classification, mIoU / mF1, ours vs bilinear:**

| Task | Bilinear | Ours |
| --- | --- | --- |
| Flood mapping S2 | 84.9 / 91.4 | 88.4 / 93.6 (+3.5\* mIoU) |
| Flood mapping S1+S2 | 84.4 / 91.1 | 87.2 / 92.9 (+2.8\*) |
| Burn scars | 77.9 / 86.4 | 78.2 / 86.6 (+0.3\*) |
| Cashew | 30.7 / 44.7 | 34.2 / 48.3 (+3.4\*) |
| Crop types | 36.9 / 52.1 | 38.5 / 53.7 (+1.6\*) |
| Marine pollution (MADOS) | 70.3 / 79.1 | 72.3 / 80.6 (+2.0\*) |

On marine pollution, ours ties the best released upsampler and beats JAFAR (+2.4\*). mF1 moves with mIoU (per class, F1 = 2·IoU/(1+IoU)).

**Raw bands with a small conv head** (two 3×3 convolutions) are ahead of every linear-head method on flood mapping (79.8 BF1, 91.5 mIoU) and cashew (73.4, 57.3). They are behind ours on burn scars (−2.1 BF1) and crop types (−3.2). For spectrally defined classes such as water, a few raw pixels with spatial context go a long way.

### 6.2 Where the gain comes from

**The guidance image.** With another chip's image, the same model's BF1 falls:
- flood mapping: 66.3 → 30.9 (bilinear: 29.7);
- cashew: 66.5 → 47.1;
- burn scars: 25.1 → 17.9;
- crop types: 16.2 → 11.6.

mIoU falls below bilinear, and biomass RMSE rises by 10.3.

**Recall, and precision where it works.** Boundary recall rises on every task, about threefold:
- flood mapping 19.5 → 60.9;
- cashew 25.0 → 77.5;
- burn scars 14.1 → 44.2;
- crop types 23.9 → 57.1.

Precision also rises on flood mapping (62.4 → 72.8) and cashew. On burn scars and crop types it stays at 17% and 9%: most added edges are not in the labels. That is the upsampler's main failure mode. Two factors contribute:
- a fine speckle in its features;
- coarse or incomplete labels: burn scars are labelled at 30 m, and 42% of crop-type pixels are unlabelled.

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

### 6.4 Literature upsamplers retrained for TerraMind-base

JAFAR, FeatUp and UPLiFT were trained with their authors' code and defaults on our tiles, capped at our training time. JAFAR and UPLiFT completed their default lengths; FeatUp reached 12% of its default length.
- **JAFAR** is the strongest: second-best on flood mapping and best on cashew boundaries.
- **FeatUp and UPLiFT** barely sharpen boundaries (flood mapping 28.9 and 27.2 BF1, against 29.7 for bilinear).
- **Ours vs the best retrained method:** better on flood mapping (+7.0\*), burn scars (+8.1\*) and crop types (+2.2\*); worse on cashew (−3.5\*).

### 6.5 Reference: a full decoder

We trained TerraMind-base + UPerNet (3 seeds) as a reference, alone and with our 224×224 features or the raw bands concatenated to its last feature map before its classifier.

| Task | UPerNet: BF1 / mIoU | + ours: BF1; mIoU vs UPerNet |
| --- | --- | --- |
| Flood mapping S2 | 72.3 / 90.1 | +1.2\* [0.3, 1.8]; +0.4\* |
| Flood mapping S1+S2 | 71.3 / 90.1 | +1.2\*; +0.1 n.s. |
| Burn scars | 41.4 / 84.7 | −1.3\* [−2.6, −0.2]; 0.0 n.s. |
| Cashew | 96.6 / 87.2 | +0.25\*; +0.16\* |
| Crop types | 20.9 / 40.1 | −0.4\*; 0.0 n.s. |
| Marine pollution (mIoU) | 71.2 | +0.7 n.s. |
| Biomass S1+S2 (RMSE) | 40.71 | −0.59\* |

- **The decoder draws sharper boundaries than any linear head.** Flood mapping: 72.3 vs 66.3 for ours; cashew: 96.6 vs 66.5.
- **Our features add little to it,** and slightly hurt boundaries where our edges are noisy.
- **Raw bands add almost nothing to UPerNet.**
- **The upsampler's value is for frozen-feature evaluation with light heads,** not as a decoder add-on.

## 7. Discussion and limitations

**What the upsampler buys.** For linear evaluation of a frozen EO encoder:
- boundaries move from the patch grid to the pixel grid on flood mapping and cashew;
- boundary recall triples on every task;
- regression error falls by 11%;
- the gain depends on the actual image and on multispectral guidance.

**Where it falls short:**
- false edges on burn scars and crop types;
- slightly sharper boundaries from JAFAR and Upsample Anything on cashew;
- raw bands with a conv head lead on flood mapping and cashew;
- a full decoder leads everywhere except marine pollution;
- S1-only inputs gain least, as the diagnostics predict.

**Limitations:**
- one encoder (TerraMind-base; a TerraMind-tiny pilot showed the same pattern);
- BF1 was not the selection criterion;
- MADOS has no BF1;
- the cashew test split has only 50 chips;
- FeatUp is under-trained under the compute cap;
- the upsamplers are single training runs (heads and decoders have 3 seeds);
- only one way of joining features into UPerNet was tested.

**Recommendations for EO feature-upsampling work:**
1. Report boundary F1 with precision and recall, not only mIoU.
2. Report a no-upsampling floor, the perfect-patch-label ceiling and a guidance control.
3. Report raw-band concatenation with a linear and a small conv head, and a decoder reference.

## 8. Future work

1. **Transfer across EO encoders: THOR, Prithvi and DOFA.**
   - **Within-encoder:** train the upsampler on each encoder and test it on the same encoder.
   - **Cross-encoder:** apply each trained upsampler, frozen and with no new parameters, to the other encoders.
2. **A universal EO upsampler.**
   - One model trained on several EO backbones and conditioned on ground-sampling distance.
   - It should work for any EO backbone, including ones it never saw.
3. **Fewer false edges:** a training signal that suppresses edges the encoder's features do not support.

## 9. Reproducibility

- **Records:** code, configs, run records (git commit, seed, checksums, timings) and per-chip counts for every number are in this repository.
- **Frozen upsampler:** checksum in `results/step_2_8_freeze_base.json`.
- **Compute (H100, billed as whole 4-GPU nodes):**
  - 32.8 GPU-h for this evaluation (Part 2c);
  - 87.5 GPU-h for the TerraMind-base training and the earlier evaluations (Part 2b);
  - 32.6 GPU-h for the TerraMind-tiny pilot.
- **Upstream issues** documented with our fixes: PANGAEA (`patches/`), TerraMesh metadata (D32), released-upsampler loading.
