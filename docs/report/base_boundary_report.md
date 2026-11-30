# Sharper boundaries from frozen TerraMind-base features (Part 2c report)

*Project: eo-feature-upsampler · Draft, 2026-12-01 · Plan: [PART2C_PLAN.md](../PART2C_PLAN.md) (D48, D49) · Tables and figures: `results/base_report/` (`scripts/base_report_summary.py`, `scripts/base_report_figures.py`)*

> **Status: draft.** Sections 1, 2 and 9 are written. The result sections are filled in after the
> Part 2c test (J19), which follows the validation gate `docs/gates/G2c_val.md`.

## 1. Scope and framing

**Scope.** This report covers one encoder, **frozen TerraMind-base**. The TerraMind-tiny study (Parts 1–2b) is documented in the [technical report](technical_report.md) and is not repeated here.

**Lead metric.** For segmentation, the report leads with **boundary F1 (BF1)** and gives mIoU and the pixel F-score (mF1) next to it. For regression (BioMassters), it reports the full set of error measures. The reasons for leading with BF1:
- **It shows what an upsampler changes.** Upsampling moves class boundaries from the 16-px patch grid to the pixel grid. mIoU barely registers that, because boundary pixels are a small share of all pixels.
- **It separates methods better.** In Part 1, the released upsamplers differed by less than 0.5 mIoU on Sen1Floods11, but by 11 BF1 points.

**What was and was not pre-registered.** This choice was made after the Part 2b test, so the report states it plainly:
- **BF1 was reported from the start.** It has been in every segmentation table since gate G0 (D29, 2026-11-24), before any upsampler was trained and before any test score existed.
- **The success criteria were not BF1.** G2's pre-registered conditions used mIoU and RMSE, and so did the choice of the frozen model (C_base, step 2.5 score). On TerraMind-base, G2 condition 1 is **not met** (D47).
- **No selection bias.** Because BF1 played no part in any selection, the BF1 results carry no selection bias.
- **Losses are shown.** Every task, subset and baseline is reported, including those where our upsampler ties or loses on BF1.

**New in this report** (all pre-specified in the plan before they ran):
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
| GEO-Bench m-SA-crop-type | crop types | 9 | S2 | 1,000 / 1,000 | |
| AI4SmallFarms | field boundaries | 2 | S2 | 8 / 10 | uninformative for every linear-head method; appendix only |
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
| Classical edge-aware filters (on the bilinear head's scores, settings tuned on validation) | guided filter, joint bilateral upsampling |
| Released natural-image upsamplers (RGB guidance) | AnyUp (paper and multi-backbone weights), NAF, Upsample Anything |
| Literature upsamplers trained for TerraMind-base (RGB guidance; authors' code and defaults, capped at our training time, 200 min on one H100) | JAFAR, FeatUp (JBU), UPLiFT |
| Raw-band baselines | bilinear features + the standardized raw bands, with a linear head and with a small conv head (two 3×3 convolutions, 64 channels) |
| Ours | C_base, linear head; and the same with another chip's guidance image (control) |
| Decoders (PANGAEA training, frozen encoder, 3 seeds) | UPerNet; UPerNet + raw bands; UPerNet + our features |

**The decoder arms** differ only in what joins UPerNet's 1/4-resolution fused feature map before its 1×1 classifier:
- that map is upsampled bilinearly to 224;
- then nothing (plain UPerNet), the raw bands, or our 224×224 features of the encoder's last block is concatenated to it.

Because the classifier is linear, arms 2 and 3 equal plain UPerNet's output plus a jointly trained linear head on the extra features (`eoup.eval.pangaea_fusion`).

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
  - For binary tasks, the main class's IoU and F1 (water, burn scar) are also given.
- **Regression:**
  - RMSE, MAE and bias (Mg/ha);
  - R² = 1 − SSE / SST over all scored pixels of the split;
  - RMSE per target quintile, with quintile edges from the validation labels.

### 2.5 Protocol and statistics

- **Windows:** fixed 224×224. At evaluation, overlapping windows are averaged.
  - On every reported task, window offsets are multiples of 16 px. So the patch grids of overlapping windows coincide, and the no-upsampling baseline stays a 16-px block map.
- **Selection:** every choice is made on validation.
  - Decoders keep their best epoch on validation, as PANGAEA does.
  - Test is scored once (D38 protocol), after the gate.
- **Scoring:** decoders are scored with the same scorer, on the same windows, as the linear-head methods, so they pair in the bootstrap.
  - Our scorer and PANGAEA's evaluator agree on a decoder checkpoint (smoke test: 78.63 vs 78.65 mIoU).
- **Statistics:**
  - gains come from a paired bootstrap over chips: 1,000 resamples, one shared set per task and subset, seeds averaged;
  - intervals are 95%;
  - "\*" marks an interval that excludes 0.

## 3. Segmentation results

*To be filled after J19.*

## 4. Where the boundary gain comes from

*To be filled after J19:*
- the no-upsampling floor;
- boundary precision vs recall;
- 1 vs 2 px;
- the guidance control;
- RGB-only vs multispectral guidance (validation, G1-base).

## 5. Regression (BioMassters)

*To be filled after J19.*

## 6. Decoders: does the upsampler help UPerNet?

*To be filled after J19.*

## 7. Trained literature upsamplers

*To be filled after J19.*

## 8. Limitations

*To be completed with the results.* Known so far:
- one encoder;
- C_base was selected on mIoU/RMSE, not BF1;
- MADOS has no BF1;
- the cashew test split has 50 chips;
- under the compute cap, FeatUp reaches only ≈ 12% of its default training length on TerraMind-base (0.29 steps/s; smoke test J17);
- the S1-only weakness from Part 2b remains.

## 9. Future work

1. **Transfer across EO encoders: THOR, Prithvi and DOFA.**
   - **Within-encoder:** train the upsampler on each encoder and test it on the same encoder.
   - **Cross-encoder:** apply each trained upsampler, frozen and with no new parameters, to the other encoders. The feature-unification layer accepts any feature dimension.
2. **A universal EO upsampler.**
   - One model trained on several EO backbones and conditioned on ground-sampling distance.
   - It should work for any EO backbone, including ones it never saw.
   - The test: held-out encoders, with no new parameters.

## 10. Cost

*To be filled:* billed GPU-h of J17–J19 against the 65 GPU-h cap (`scripts/compute_spend.py --since 2026-12-01T00:00 --cap 65`).
