# Feature Upsampling for Frozen Earth-Observation Foundation Models: Technical Report (Parts 1–2d)

*Project: eo-feature-upsampler · Status: 2026-12-03, after the Part 2d test (D57) · Compute: JURECA-DC (JSC), account hai_1367*

## Abstract

Frozen Earth-observation (EO) foundation models describe each 16×16-pixel patch with one feature vector, but dense tasks need one prediction per 10 m pixel. This report documents a two-part study of *feature upsampling* for the frozen TerraMind-tiny encoder on five PANGAEA benchmark tasks, using Sentinel-1 (radar) and Sentinel-2 (optical) inputs.

**Part 1 (diagnostics).** We built and validated the evaluation pipeline, reproducing published TerraMind scores. We then measured:
- the headroom for better upsampling;
- the best score an attention-averaging upsampler could reach with a linear head;
- whether TerraMind's features are valid training targets under magnification and sub-patch shifts.

We also evaluated released natural-image upsamplers, classical edge-aware filters and raw-band baselines.

**Part 2 (method).** We trained a modality-aware variant of AnyUp, with separate S1 and S2 input layers, on 50,000 balanced TerraMesh tiles, using TerraMind's own features as targets. A crop-magnification objective clearly beat a shifted-window objective on validation. The frozen model was scored once on test.

**Results on test** (linear heads, 3 seeds, 95% paired-bootstrap intervals):
- **Flood mapping (S2):** +3.5 mIoU [1.9, 4.9] and +34 boundary F1 over bilinear upsampling.
- **Biomass:** RMSE lower by 5.9 Mg/ha [5.8, 6.1].
- **Released upsamplers and classical filters:** beaten by 1.7–2.8 mIoU on flood mapping.
- **Raw-band concatenation** (bilinear features plus the raw pixel bands, linear head) matches or beats it on flood mIoU, but not on boundaries.
- **Marine-pollution gains** are not significant.

Two of the five pre-registered success conditions (gate G2) failed. The project was stopped and written up.

**Part 2b (extension).** Three additions, each scored once on test:
- **Trained literature upsamplers.** JAFAR, FeatUp and UPLiFT, trained for TerraMind with their authors' code under our compute budget, are serious baselines. FeatUp wins on marine pollution and burn scars, and JAFAR is slightly better on biomass (0.16 Mg/ha). Our model stays clearly best on flood mapping.
- **Two new Sentinel-2 datasets from GEO-Bench.** Applied without retraining, our frozen model helps on both. It meets the pre-registered minimum gain on SA-crop-type but not on cashew plantations.
- **TerraMind-base.** Redoing the study on the larger encoder reproduces the main result. The model with AnyUp initialization is selected. Multispectral input clearly beats RGB-only input (the ablation missing in Part 2), and an upsampler trained on S1 only does not fix the S1 weakness.

**Part 2c (boundary study on TerraMind-base).** The project moved to TerraMind-base and to boundary F1 (BF1) as the lead metric (D51). BF1 had been reported since G0, but selection used mIoU and RMSE. The study added four pieces: a no-upsampling floor with its perfect-patch-label ceiling, JAFAR, FeatUp and UPLiFT trained for base, a guidance control, and UPerNet references. On test:
- ours raises BF1 over bilinear on every task (+4 to +37) and is the best feature upsampler on flood mapping (66.3 BF1 against a perfect-patch ceiling of 22.5);
- it ties or trails slightly elsewhere, with false edges on burn scars and SA-crop;
- inside UPerNet it adds at most about 1 BF1.

**Part 2d (four GEO-Bench-2 datasets, pre-registered).** Fields of The World, Kuro Siwo (radar floods), CloudSEN12 and PASTIS, with comparisons fixed before any number was seen. On test:
- the boundary gain over bilinear holds on all four (+10.4 to +26.8 BF1, significant), and ours beats the perfect-patch ceiling on all four;
- **ours is not the best upsampler on any of them:** JAFAR leads on field and parcel boundaries (3 to 6 BF1), joint bilateral upsampling on radar (8 BF1), and Upsample Anything ties ours on two datasets;
- two of the three stated expectations were wrong.

**Cost:** 200.7 billed H100 GPU-hours in total: 12.6 for Part 1, 20.0 for Part 2, 87.5 for Part 2b, 32.8 for Part 2c and 47.8 for Part 2d.

---

## 1. Introduction

**Context.** Geospatial foundation models such as TerraMind are pretrained on 224–256 px inputs with 16-px patches and are increasingly used *frozen*: only a light task head is trained. For segmentation and pixel-wise regression, the 14×14 patch feature map must be brought back to 224×224. Benchmarks such as PANGAEA either upsample bilinearly or train a full decoder (UPerNet, 28 M parameters).

**Feature upsamplers.** Computer vision has produced task-agnostic feature upsamplers (FeatUp, JAFAR, LoftUp, AnyUp, NAF, Upsample Anything) that use the full-resolution image to place feature boundaries. All were built for RGB images and natural-image encoders such as DINOv2. Whether they help a frozen EO encoder with multispectral and radar input was open.

**Research questions** (from the research plan, `docs/RESEARCH_PLAN.md`):
1. **Headroom:** how much can better upsampling improve each task?
2. **Transfer:** do released natural-image upsamplers help TerraMind, and do they actually use the image?
3. **Own model:** does an upsampler trained for TerraMind, guided by S1 and S2, beat them and simpler baselines?

**Way of working.**
- **Gates.** The plan is split into parts separated by gates (G0, G1, G2). At each gate a report is written and the PI decides.
- **No test before G2.** Every choice is made on validation, and the test split is locked in code until G2.
- **Decision log.** Every deviation from the plan is logged with date, reason and approver: `docs/decisions.md`, D1–D57.
- **Spending caps** set by the PI: 15 GPU-h for setup + Part 1, 30 GPU-h for Part 2, 103 GPU-h for Part 2b, 65 GPU-h for Part 2c and 52 GPU-h for Part 2d.

## 2. Setup and infrastructure

### 2.1 Compute and environment

- **Hardware:** JURECA-DC partition `dc-hwai`, 4× H100 per node. Nodes are billed whole, so jobs pack four independent runs per node.
- **Software:** uv-managed Python 3.12 environment with torch 2.7 + NATTEN 0.20.1, TerraTorch 1.2.14 (TerraMind), and PANGAEA, AnyUp, NAF and Upsample Anything pinned in `third_party/`.
- **Jobs:**
  - every job has a background checker;
  - every run writes a record: config, git commit, seed, checksums, timings, peak memory and per-chip counts;
  - spend is tracked from `sacct`.

### 2.2 Tasks and data

| Task | Dataset | Metric | Inputs | Role (fixed at G0) |
| --- | --- | --- | --- | --- |
| Flood mapping | Sen1Floods11 (hand-labelled) | mIoU | S1, S2, S1+S2 | primary |
| Marine pollution | MADOS | mIoU | S2 | primary |
| Biomass | BioMassters, single date | RMSE | S1, S2, S1+S2 | primary (regression) |
| Burn scars | HLS Burn Scars, 30 m | mIoU | S2 | secondary |
| Field boundaries | AI4SmallFarms | mIoU | S2 | secondary (uninformative) |
| Cashew plantations (Part 2b) | GEO-Bench m-cashew-plant | mIoU | S2 (12 bands) | GEO-Bench primary (gap 42.6) |
| Crop types (Part 2b) | GEO-Bench m-SA-crop-type | mIoU | S2 (12 bands) | GEO-Bench primary (gap 4.5) |
| Field boundaries (Part 2d) | GEO-Bench-2 Fields of The World | BF1 | S2 (RGB + NIR) | pre-registered (§8) |
| Flood mapping, radar (Part 2d) | GEO-Bench-2 Kuro Siwo | BF1 | S1 | pre-registered |
| Clouds and shadows (Part 2d) | GEO-Bench-2 CloudSEN12 | BF1 | S2 (12 bands) | pre-registered |
| Crop parcels (Part 2d) | GEO-Bench-2 PASTIS, 128-px chips | BF1 | S2 (10 bands) | pre-registered |

Inventory and band mapping: `docs/data.md`.

- **TerraMind inputs:** each dataset's bands are mapped to TerraMind's modalities and standardized with TerraMind's pretraining statistics. Missing bands are zero, which equals band subsetting (D6).
- **BioMassters:** has no published split loader; we used the March scenes from the Hugging Face archives and a seeded 90/10 train/val split (D14, D15).
- **Training data (Part 2):** TerraMesh SSL4EO-S12 shards (§5.1).
- **Overlap:** 67,306 TerraMesh tiles within 5 km of any evaluation chip are excluded (step 1.2). MADOS and BioMassters are not georeferenced, so their overlap cannot be checked.

### 2.3 Evaluation protocol

- **Windows:** fixed 224×224; overlapping windows are averaged at evaluation (D3).
- **Heads:** linear heads trained on the exact upsampled features at 2,048 sampled pixels per window, identical across methods. On validation this matches full-pixel training within 0.5 mIoU (D20).
- **Training:** AdamW, lr 1e-4, 80 epochs, 3 seeds trained jointly. Regression targets are standardized (D21).
- **Metrics:**
  - mIoU, per-class scores, main-class IoU;
  - **boundary F1 at 1 and 2 px**, reported alongside mIoU from G0 on (D29), except for MADOS, whose validation labels contain only 306 class-boundary pixels;
  - RMSE, MAE, bias and error by target quantile for regression.
- **Statistics:** paired bootstrap over chips, 1,000 resamples, seeds averaged; 95% intervals.

### 2.4 Baselines

- **Bilinear** upsampling of patch features.
- **Classical filters:** guided filter and joint bilateral upsampling (JBU) of the bilinear head's scores, tuned on validation.
- **Raw-band concatenation:** bilinear features plus the standardized raw bands, with a linear head and with a small convolutional head.
- **E0:** released AnyUp (paper and multi-backbone weights).
- **NAF** and **Upsample Anything** (authors' code).
- **Full decoders:** TerraMind-tiny + UPerNet, and UNet from scratch (1 seed).
- **Trained literature upsamplers (Part 2b):** JAFAR, FeatUp (JBU) and UPLiFT, trained for TerraMind (§6.1).

The released upsamplers take an RGB guidance image built from B4/B3/B2, clipped at 3000 DN (D18).

## 3. Part 1: diagnostics (validation)

### 3.1 Pipeline check (step 1.1)

TerraMind-B + UPerNet, scored on validation, against published TerraMind-B scores on test:

| Task | Ours (val) | Reference (test) | Difference |
| --- | --- | --- | --- |
| Sen1Floods11 | 89.8 | 90.6 | −0.8 |
| HLS | 88.3 | 82.4 | +5.9 |
| MADOS | 75.4 | 69.5 | +5.9 |
| AI4SmallFarms | 40.7 | 28.1 | +12.5 |

- No task is more than 3 points below its reference, so the check passes as a one-sided check (D26).
- Being *above* the reference reflects the validation-vs-test difference, best-epoch selection and our normalization; a pipeline bug would push scores down.

### 3.2 Headroom (steps 1.7, 1.8)

| Task | Ceiling: patch-perfect labels + bilinear | Bilinear + linear head | Bound for an averaging upsampler (linear head) |
| --- | --- | --- | --- |
| Sen1Floods11 S2 | 87.8 mIoU | 81.1 | 92.6 |
| MADOS | 93.0 | 45.4 | 59.1 |
| HLS | 96.3 | 71.2 | 88.9 |
| AI4SmallFarms | 43.5 | 35.8 | 35.9 |
| BioMassters S2 (RMSE) | 49.7 | 56.6 | 33.2 |

- Large headroom exists everywhere except AI4SmallFarms. There, the target class (thin field boundaries) never wins at patch level, so every linear-head method predicts background.

### 3.3 Are TerraMind's features valid training targets? (steps 1.5, 1.6)

| Encoder / input | Magnified-crop consistency (normalized) | Gap to DINOv2 | Sub-patch shift sensitivity r |
| --- | --- | --- | --- |
| DINOv2 ViT-S/14 (Imagenette) | 0.79 | — | — |
| TerraMind-tiny, S2 | 0.76 | 0.04 | 0.67 |
| TerraMind-tiny, S1 GRD | 0.39 | 0.41 | 0.76 |
| TerraMind-tiny, S1 RTC | 0.52 | 0.27 | 0.79 |

- **Magnified crops:** for S2, TerraMind describes them as consistently as DINOv2 does. For S1 it does not (threshold: 0.2 below DINOv2).
- **Sub-patch shifts change the features substantially:** r = (1−s(8))/(1−s(16)) is well above the 0.1 threshold for every modality.
- **G0 consequence:** the shifted-window objective (B) was put first.

### 3.4 Released upsamplers, filters and raw bands (steps 1.10–1.14)

Gain over bilinear upsampling, on validation (linear heads unless stated; 3 seeds). mIoU points for segmentation; RMSE change in Mg/ha for BioMassters, where negative is better. The last column is boundary F1 on Sen1Floods11 S2 (bilinear: 25.2).

| Method | Sen1Floods11 S2 | Sen1Floods11 S1+S2 | MADOS | HLS | BioMassters S2 (RMSE) | BioMassters S1+S2 (RMSE) | BF1, Sen1Floods11 S2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Guided filter | +0.66 | +0.64 | +0.64 | +0.50 | −1.97 | −1.91 | 29.9 |
| Joint bilateral (JBU) | +0.82 | +0.82 | +1.90 | +0.68 | −4.67 | −4.56 | 38.1 |
| E0: AnyUp (paper) | +1.44 | +1.34 | +1.84 | +0.48 | −4.02 | −3.84 | 43.5 |
| E0: AnyUp (multi) | +1.10 | +1.13 | +2.58 | +0.38 | −4.03 | −3.91 | 41.2 |
| NAF | +1.12 | +1.03 | **+4.28** | +0.35 | −3.94 | −3.91 | 36.3 |
| Upsample Anything | +0.98 | +0.99 | −3.29 | — | — | — | 47.1 |
| Raw-band concat (linear) | +2.75 | +4.30 | +0.21 | +0.64 | −5.36 | −5.48 | 39.6 |
| Raw-band concat (conv head) | **+9.96** | **+9.09** | **+23.22** | **+8.87** | **−13.21** | **−14.45** | **75.7** |
| *Control: AnyUp (paper), random guidance* | *−1.69* | — | *−2.91* | *−0.77* | *+1.72* | — | *26.5* |
| *Control: AnyUp (multi), random guidance* | *−1.92* | — | *−3.92* | *−0.72* | *+1.95* | — | *24.8* |

"—" = not run: Upsample Anything ran on the primary segmentation tasks only (D23), and the controls ran on the S2 subset only. Full tables with 95% intervals: `results/g0/`.

- **Released upsamplers help only a little.** E0 adds +1.1 to +1.4 mIoU on Sen1Floods11 S2 and lowers BioMassters RMSE by about 4 Mg/ha. On MADOS, NAF is best among the feature upsamplers (+4.3). Upsample Anything hurts on MADOS, whose RGB guidance is nearly black.
- **They do use the image.** With another chip's guidance image (the control rows), they score *below* bilinear.
- **Boundary F1 separates upsamplers far better than mIoU.** On Sen1Floods11 S2, the mIoU gains differ by less than 0.5, but boundary F1 ranges from 36 to 47 against bilinear's 25.
- **Raw-band concatenation is strong.** With a linear head it beats every feature upsampler on Sen1Floods11 and BioMassters. With a small convolutional head it gains +9 to +23 mIoU.

### 3.5 Gate G0 (approved 2026-11-24; `docs/gates/G0.md`)

1. **Objective:** B first. Step 2.5 still compares both objectives.
2. **Primary tasks:** Sen1Floods11, MADOS, BioMassters. HLS is secondary by design (30 m); AI4SmallFarms is secondary because it is uninformative.
3. **Minimum gain over bilinear:** 10% of the step 1.7 distance, i.e. Sen1Floods11 1.2 mIoU, MADOS 0.7 mIoU, BioMassters 5.0 RMSE. Against raw-band concatenation, the interval need only lie above 0. **UPerNet margin:** 2 mIoU.
4. **Run C added:** a run initialized from AnyUp's weights.
5. **S1 product:** GRD.
6. **Best baseline per task:** recorded as the bar for Part 2.

## 4. Part 2: the modality-aware upsampler

**Budget and scope.** The PI set a 30 GPU-h budget and asked for the most promising experiments (D31). Dropped from the plan:
- input variant V2;
- trained literature upsamplers (FeatUp, JAFAR, UPLiFT);
- the G1 fallback;
- 3-seed decoder references;
- step 2.12(b);
- step 2.13.

### 4.1 Training data (step 2.1)

- **Source:** TerraMesh SSL4EO-S12, the only TerraMesh source with S1 GRD: 24 of 96 shards, chosen at random.
- **Selection:** 50,000 tiles, balanced by the majority class of TerraMesh's land-cover layer (D33). Six classes get ~7,700 tiles each; snow/ice 3,736 and flooded vegetation 315.
- **Allowed modalities per tile:**
  - S1 is always allowed;
  - S2 only if ≤ 20% of the tile is cloud, shadow or no data (89% of tiles);
  - S1+S2 only if acquired ≤ 7 days apart (64% of tiles).
- **Metadata bug found:** TerraMesh's `train_metadata.parquet` lists the wrong S1 date for three of four SSL4EO-S12 seasons. Taken at face value, only 19% of tiles would allow S1+S2; the timestamps in the data files give 76% (D32).
- **Storage:** the tiles were repacked into 50 compact shards (53 GB); the 255 GB of originals were deleted.

### 4.2 Model (step 2.2)

- **Base:** AnyUp's architecture, unchanged except for the input layer: guidance encoder, feature unification, window cross-attention (≤ 5×5 patches), RoPE.
- **Two input layers:** 1×1 convolutions without bias, one over the 12 S2 L2A bands and one over S1 VV/VH. Their outputs are averaged per pixel over the modalities valid there (no cloud, data present).
- **Missing bands** are zero. During training, S2 is randomly reduced to an evaluation dataset's band set (p = 0.5), so the layer handles 4 to 13 bands (D34).
- **Variant V3:** AnyUp's original RGB input layer.

### 4.3 Objectives (step 2.3)

Both objectives use TerraMind's features as targets and AnyUp's loss (cosine + min-max MSE). Patches more than half invalid are left out of the loss (D35).

- **A, crop magnification:** the 28×28 output over a 112×112 crop must match TerraMind's features of the crop magnified 2×. Plus AnyUp's consistency terms (downsampling, guidance augmentation).
- **B, shifted windows:** 16×16 averages of the 224×224 output must match TerraMind's features of the window shifted by 1–15 px. Plus input consistency.

**Overfit test (64 tiles).** Each objective's model beats bilinear on its own held-out loss. But **released AnyUp is worse than bilinear on objective B's loss**, though better downstream. B's loss only constrains 16-px averages and leaves structure finer than a patch free. This later explained B's poor showing.

### 4.4 Training and selection (steps 2.4–2.6; gate G1)

- **Short run (step 2.4):** objective B, 6k steps. No pipeline errors; boundary F1 already up +22 on Sen1Floods11.
- **Four runs in parallel on one node** (J5), 60k steps each (AnyUp: 100k; budget, D36): A, B, C (objective B + AnyUp initialization) and V3 (objective B, RGB only). AdamW lr 2e-4, batch 4; 1.4 h for B, C and V3, 2.8 h for A.

**Selection on validation.** The score is the mean gain over bilinear in units of the G0 minimum gain:

| Run | Score | vs best |
| --- | --- | --- |
| **A** (crop, random init) | **1.90 [1.35, 2.48]** | — |
| C (shift, AnyUp init) | 1.25 [0.76, 1.77] | −0.65 [−0.97, −0.33] |
| B (shift, random init) | 0.90 [0.49, 1.35] | −1.00 [−1.34, −0.66] |
| V3 (shift, RGB only; S2 subsets) | tie with B: +0.14 [−0.33, +0.61] | — |

**Gate G1** (`docs/gates/G1.md`):
- **Run A was chosen.** It beats bilinear and both filters on every subset with S2 except MADOS vs JBU (n.s.).
- **The condition fails on S1-only inputs.** There, objective A's targets are weak (step 1.5), and on BioMassters S1 runs B and C did better.
- **PI decision (D37):** freeze A and go to test without the S1/S2-only fallback runs. The RGB-vs-multispectral ablation under objective A stays unanswered.

## 5. Test evaluation (steps 2.8–2.12; gate G2)

**Protocol.**
- Run A was frozen with a checksum (`results/step_2_8_freeze.json`).
- Test is scored once, with every choice from validation (D38):
  - saved linear heads;
  - filter settings from validation;
  - conv and control heads retrained with the validation settings and seeds.
- A dry run of the test script on validation reproduced the recorded validation scores exactly.

### 5.1 Main results (test)

| Task, subset | Ours | vs bilinear | vs raw-band (linear) | vs best released | vs best filter | BF1 vs bilinear |
| --- | --- | --- | --- | --- | --- | --- |
| Sen1Floods11 S2 | 87.11 | **+3.49** [1.87, 4.90] | +0.48 n.s. | **+2.09** [0.79, 3.11] | **+2.75** | **+33.7** |
| Sen1Floods11 S1+S2 | 84.06 | **+2.73** [1.83, 3.63] | −3.04 [−7.53, −0.86] | **+1.66** | **+1.97** | **+29.9** |
| Sen1Floods11 S1 | 79.56 | **+1.72** [1.08, 2.43] | −0.59 n.s. | — | −0.54 n.s. | **+20.9** |
| MADOS | 40.23 | +1.80 n.s. | +0.35 n.s. | −1.37 n.s. | +0.49 n.s. | — |
| BioMassters S2 (RMSE) | 50.80 | **−5.93** [−6.05, −5.79] | **−0.57** | **−1.86** | **−1.23** | — |
| BioMassters S1+S2 (RMSE) | 49.93 | **−5.58** | **−0.15** | **−1.57** | **−1.00** | — |
| BioMassters S1 (RMSE) | 58.56 | −0.61 | +0.65 (worse) | — | +0.43 (worse) | — |
| HLS (secondary) | 72.20 | −0.09 n.s. | −0.64 | −0.41 | −0.54 | +7.1 |

**Validation → test.** Gains over bilinear agree closely (Sen1Floods11 S2 +3.45 → +3.49; BioMassters S2 −5.92 → −5.93). The exception is MADOS (+3.50 → +1.80), whose test split is harder for every method: UPerNet goes from 69.0 to 57.0.

**Guidance control (step 2.11a).** With another chip's guidance image, scores drop far below bilinear:

| Task | Correct minus random guidance |
| --- | --- |
| Sen1Floods11 | +8.3 mIoU |
| MADOS | +16.7 mIoU |
| HLS | +3.1 mIoU |
| BioMassters | −11.8 RMSE |

**Qualitatively**, our features keep field edges, roads and shorelines that bilinear features blur into 16-px blocks. They also show some fine speckle texture, likely from the S1 guidance (`docs/paper/figures/fig_qualitative_sen1floods11.png`).

### 5.2 Convolutional heads and full decoders (step 2.12a)

| Test | Ours + conv head | Raw-band + conv head | TerraMind-tiny + UPerNet | UNet (scratch) |
| --- | --- | --- | --- | --- |
| Sen1Floods11 S1+S2 | 88.85 | 91.78 | 88.58 | 90.02 |
| MADOS | 56.30 | 56.93 | 56.98 | 54.43 |
| BioMassters S1+S2 (RMSE) | — | 40.94 | 41.63 | 36.77 |

- **Cost per 224 window** (H100, bf16, batch 8): ours + conv head 6.3 ms and 4.1 GB peak memory; UPerNet 2.0 ms and 0.8 GB.
- **Trainable parameters:** 1.0 M vs 28.0 M.

### 5.3 Gate G2 (`docs/gates/G2.md`)

| # | Condition | Outcome |
| --- | --- | --- |
| 1 | ≥ 2 primary segmentation tasks + BioMassters: gain above the minimum over bilinear and above 0 over raw-band concatenation | **Fails.** BioMassters passes. Sen1Floods11 loses to raw-band concatenation; MADOS's gain is n.s. |
| 2 | No subset significantly worse than bilinear | Holds |
| 3 | S2 subsets not worse than E0, NAF, Upsample Anything | Holds |
| 4 | Beats all of them on ≥ 1 subset with S1 | Holds (Sen1Floods11 S1+S2, BioMassters S1+S2) |
| 5 | Conv head within 2 mIoU of UPerNet at lower memory or time | **Fails.** Within the margin, but 3× slower and 5× the memory |

**PI decision (D39):** stop experiments and write up Parts 1–2. Part 3 (transfer to other encoders) does not start. The paper draft is `docs/paper/draft.md`.

## 6. Part 2b: trained literature upsamplers, GEO-Bench, TerraMind-base

**Plan.** [PART2B_PLAN.md](../PART2B_PLAN.md), approved 2026-11-29 (D40), cap 103 GPU-h.
- **Packages:** (A) trained literature upsamplers, (B) two GEO-Bench datasets, (C) TerraMind-base.
- **Gates:** packages A and B were judged on validation first (`docs/gates/G2b_AB.md`, D44). Package C had its own validation gate (`docs/gates/G1_base.md`, D46).
- **Test:** all three were scored on test in one job (J16) with the D38 protocol (`docs/gates/G2b_test.md`).
- **Second test evaluation:** G2's test of run A (§5) is unchanged. These scores are a second, separately reported evaluation.

### 6.1 Trained literature upsamplers (package A, TerraMind-tiny)

**Setup (D41).**
- **Methods:** JAFAR, FeatUp (JBU variant) and UPLiFT, each with its authors' architecture, loss, optimizer and default length.
- **What we supply:** our TerraMesh tiles, the frozen TerraMind-tiny backbone, and the RGB guidance image.
- **Compute cap:** run A's training time (167 min on one H100).
- **Training:** JAFAR ran 100k steps (51 min) and UPLiFT 40k (41 min). FeatUp hit the cap at 8,842 of its 29,572 default steps, because its objective runs the encoder five times per step.
- **Not trained:** LoftUp, which needs SAM pseudo-labels for every training image.
- **Code change:** FeatUp's compiled `AdaptiveConv` was replaced by an equivalent PyTorch sum, unit-tested against the C++ loop.

**Test, gain over bilinear (main metric):**

| Task, subset | JAFAR | FeatUp | UPLiFT | Run A |
| --- | --- | --- | --- | --- |
| Sen1Floods11 S2 | +0.75 | +1.08* | +1.67* | **+3.49*** |
| Sen1Floods11 S1+S2 | +0.55 | **+3.04*** | +0.96 | +2.73* |
| MADOS | +1.23 | **+4.31*** | −1.35 | +1.80 |
| BioMassters S2 (RMSE) | **−6.09*** | −2.15* | −5.37* | −5.93* |
| BioMassters S1+S2 (RMSE) | **−5.94*** | −2.16* | −5.09* | −5.58* |
| HLS (secondary) | −2.52* | **+1.18*** | +0.03 | −0.09 |

**Run A against the trained methods:**
- **Sen1Floods11 S2:** run A beats all three (+1.8 to +2.7 mIoU*). Its boundary F1 is far higher (+33.7 over bilinear, against +1.2 to +26.3).
- **FeatUp:**
  - it ties with run A on Sen1Floods11 S1+S2 in mIoU, but gains only +2.5 BF1 to run A's +29.9;
  - it is ahead on MADOS (−2.5 for run A, n.s.) and on HLS (−1.3* for run A).
- **JAFAR** is slightly better on BioMassters: 0.16 (S2) and 0.36 (S1+S2) Mg/ha, both significant.

**G2 condition 3 against the trained methods:** it fails against JAFAR on BioMassters S2. On validation the same difference (0.10) was not significant. All other comparisons pass.

Full table: `docs/paper/tables/tab_trained_upsamplers.md`.

### 6.2 GEO-Bench segmentation (package B)

**Tasks (D42).** The two GEO-Bench segmentation tasks that match TerraMind's sensors:
- **m-cashew-plant:** Benin; 1,350 / 400 / 50 chips (train / val / test).
- **m-SA-crop-type:** South Africa; 3,000 / 1,000 / 1,000 chips.

The other four GEO-Bench segmentation tasks are sub-metre aerial imagery and were excluded.

**Data handling:**
- **Reading:** the original zip files are read in place, with one handle per process (a shared handle corrupted reads in forked workers).
- **Labels:** "no data" (and cashew's "uncertain") are ignored.
- **SA-crop units:** its 8-bit S2 values are read as reflectance × 255. With this, the atmosphere-dominated bands agree with m-cashew-plant.
- **Pre-registered minimum gains:** 4.26 mIoU (cashew) and 0.45 (SA-crop), by the G0 rule.

**Test** (run A frozen, never trained on these data):

| Method | Cashew mIoU | Cashew BF1 | SA-crop mIoU | SA-crop BF1 |
| --- | --- | --- | --- | --- |
| Bilinear | 27.5 | 32.0 | 27.0 | 10.1 |
| Best released upsampler | 29.8 (NAF) | 67.0 (UA) | 28.2 (AnyUp) | 13.8 (NAF) |
| UPLiFT (trained) | 29.4 | 53.0 | 29.5 | 16.4 |
| Raw-band concat (linear) | 30.8 | 56.1 | 27.1 | 10.6 |
| **Run A** | 30.3 | 66.7 | 28.8 | 13.5 |
| Raw-band concat + conv head | 44.1 | 68.3 | 34.8 | 13.6 |
| TerraMind-tiny + UPerNet | 81.5 | — | 37.0 | — |
| UNet (scratch) | 95.6 | — | 33.4 | — |

**Results against the pre-registered rule:**
- **SA-crop passes:** +1.83* over bilinear (minimum 0.45) and +1.73* over raw-band concatenation.
- **Cashew fails:** +2.76* is below the 4.26 minimum, and run A is −0.52* against raw-band concatenation. Its boundaries are far sharper (+34.7 BF1).

**Decoders dominate cashew.** Every linear-head method stays near 30 mIoU there, while UPerNet and UNet reach 81–96. The task is decided by the decoder, not by feature resolution.

### 6.3 TerraMind-base (package C)

**Setup (D43).**
- **Pipeline:** Part 1's evaluation repeated with the 768-d TerraMind-base features. Windows and Upsample Anything kernels are unchanged, because they depend only on the image.
- **Four objective-A runs**, 60k steps each, on one node (189–200 min):

  | Run | Init | Input | Training data |
  | --- | --- | --- | --- |
  | A_base | random | S1 + S2 | S2 or S1+S2 |
  | C_base | AnyUp | S1 + S2 | S2 or S1+S2 |
  | V3_base | random | RGB only | S2 or S1+S2 |
  | S1_base | random | S1 + S2 | S1 only (the G1 fallback) |

**Selection on validation (G1-base, D46):**

| Comparison | Result |
| --- | --- |
| C_base vs A_base (step 2.5 score) | C_base 1.94 [1.17, 2.69] vs 1.71; difference −0.23 [−0.42, −0.07] for A_base |
| A_base vs V3_base: multispectral vs RGB-only, same init and objective | Multispectral better on 5 of 6 subsets: Sen1Floods11 S2 +2.3* mIoU and +10.0* BF1; BioMassters S2 −0.61* RMSE; HLS +0.75*; MADOS n.s. |
| S1_base vs C_base, on the S1 subsets | S1_base slightly worse: −0.10* in normalized gain |

**What the selection shows:**
- **The step 2.6 question is answered:** under objective A, multispectral input beats RGB-only input. Under objective B, on tiny, the two input variants tied.
- **Training on S1 only does not fix the S1 weakness.**
- **C_base was frozen** (`results/step_2_8_freeze_base.json`).

**Test (C_base, TerraMind-base):**

| Task, subset | C_base | vs bilinear | vs raw-band (linear) | vs best released | vs best filter | BF1 vs bilinear |
| --- | --- | --- | --- | --- | --- | --- |
| Sen1Floods11 S2 | 88.37 | **+3.48*** | **+0.59*** | **+2.02*** | **+2.76*** | **+36.5*** |
| Sen1Floods11 S1+S2 | 87.19 | **+2.83*** | −0.95* | **+1.36*** | **+2.22*** | **+32.8*** |
| Sen1Floods11 S1 | 80.64 | **+1.60*** | −0.09 | — | −0.37* | **+23.9*** |
| MADOS | 72.29 | **+1.95*** | **+1.95*** | −0.03 | +1.40 | — |
| BioMassters S2 (RMSE) | 48.76 | **−6.19*** | **−0.70*** | **−1.51*** | **−1.59*** | — |
| BioMassters S1+S2 (RMSE) | 47.86 | **−5.82*** | **−0.25*** | **−1.13*** | **−1.25*** | — |
| BioMassters S1 (RMSE) | 57.44 | −0.72* | +0.58* (worse) | — | +0.27* (worse) | — |
| HLS (secondary) | 78.20 | +0.30* | +0.26* | −0.19* | −0.12 | +9.1* |

**Compared with tiny:**
- **Where base does better:**
  - C_base now significantly beats raw-band concatenation (linear) on Sen1Floods11 S2 and MADOS.
  - On MADOS it also beats raw bands with a conv head (66.5) and TerraMind-base + UPerNet (70.4).
- **What stays the same:**
  - S1-only inputs are weak (C_base loses to joint bilateral on both S1 subsets);
  - raw bands with a conv head stay far ahead on Sen1Floods11 (91.5) and BioMassters (42.1 RMSE).

**G2 conditions on base:**

| Condition | Result |
| --- | --- |
| 1 | Not met: Sen1Floods11 S1+S2 loses to raw-band concat; MADOS's lower bound (0.19) is below its 0.7 minimum |
| 2 | Holds |
| 3 | Holds |
| 4 | Holds |
| 5 | Not evaluated: our model with a conv head (step 2.12a) was not run on base (D47) |

**GEO-Bench on base:**
- **SA-crop:** C_base passes the rule (+1.55* over bilinear; +1.46* over raw-band concat). With 38.45 mIoU it is the best linear-head method, above raw bands with a conv head (37.5).
- **Cashew:** it fails as on tiny (+3.41*, below the 4.26 minimum; −0.61* vs raw-band concat).

Tables: `docs/paper/tables/tab_test_scores_base.md`, `tab_g2_conditions_base.md`, `tab_geobench_*.md`.

## 7. Part 2c: the TerraMind-base boundary study

**Plan.** [PART2C_PLAN.md](../PART2C_PLAN.md), approved 2026-12-01 (D48), cap 65 GPU-h. Full report: [base_boundary_report.md](base_boundary_report.md); gate: `docs/gates/G2c_val.md`.

**Change of framing (D51).** After the Part 2b test, the PI moved the project to TerraMind-base and to **boundary F1 (BF1) as the lead metric**:
- mIoU and mF1 (the per-class pixel F-score) are reported alongside, and BioMassters regression in full;
- linear-head segmentation is the main result; UPerNet is a reference, reported descriptively, not as a success condition;
- BF1 has been in every table since G0 (D29), but G2's success criteria and the model selection used mIoU and RMSE, so the framing is post-test. The reports say so.

**New experiments** (all scored once on test, D50):
- **No upsampling:** a linear head on nearest-neighbour features (one prediction per 16-px patch), and the best any such prediction can reach (perfect patch labels, from labels only).
- **JAFAR, FeatUp and UPLiFT trained for TerraMind-base** (D41 protocol, capped at C_base's 200 min). FeatUp reached 3,527 of 29,572 steps.
- **Guidance control on base:** C_base fed another chip's image.
- **Step 2.12(b):** TerraMind-base + UPerNet, plain, with the raw bands and with our features joined before its classifier; 3 seeds, scored with our scorer.

**Engineering (D49).** The base caches were rebuilt by hard-linking the tiny caches' inputs and recomputing only the features (< 1 GPU-h instead of ≈ 8). They reproduced all 14 recorded validation scores exactly.

**Test results, BF1 (1 px), linear heads:**

| Task | Bilinear | Perfect patch labels | Best alternative | **C_base** | vs bilinear | vs best alternative |
| --- | --- | --- | --- | --- | --- | --- |
| Sen1Floods11 S2 | 29.7 | 22.5 | 59.3 (JAFAR) | **66.3** | +36.6\* | +7.0\* |
| Sen1Floods11 S1+S2 | 29.0 | 22.5 | 59.1 (raw bands) | **61.9** | +32.9\* | +2.8\* |
| Sen1Floods11 S1 | 20.7 | 22.5 | 44.8 (JBU) | 44.6 | +24.0\* | −0.2 n.s. |
| HLS Burn Scars | 16.0 | 33.9 | 25.2 (AnyUp) | 25.1 | +9.1\* | −0.2 n.s. |
| GEO-Bench cashew | 34.5 | 34.8 | 70.0 (JAFAR) | 66.5 | +32.0\* | −3.5\* |
| GEO-Bench SA-crop | 12.1 | 26.9 | 17.3 (guided filter) | 16.2 | +4.1\* | −1.1\* |

**What Part 2c found:**
- **Boundaries.** Ours raises BF1 over bilinear on every task. It is the best feature upsampler on flood mapping (S2 and S1+S2), ties on S1-only flood mapping and burn scars, and trails slightly on cashew and SA-crop.
- **mIoU** gains are much smaller: +0.3 to +3.5.
- **The guidance control** drops flood-mapping BF1 from 66.3 to 30.9 (bilinear 29.7).
- **False edges are the main weakness.** On burn scars and SA-crop, boundary precision stays at 17% and 9%.
- **Retrained literature methods.** JAFAR is the strongest. FeatUp and UPLiFT barely sharpen boundaries.
- **Biomass.** RMSE falls by 6.2\* against bilinear; JAFAR ties on S2.
- **UPerNet** draws sharper boundaries than any linear head. Our features add +1.2\* BF1 on flood mapping and cost 1.3\* on burn scars; the raw bands add almost nothing.

**Cost:** 32.82 GPU-h (J17 smoke 0.92, J18 validation 30.05, J19 test 1.85).

## 8. Part 2d: four GEO-Bench-2 datasets (pre-registered)

**Plan.** [PART2D_PLAN.md](../PART2D_PLAN.md), approved 2026-12-01 (D52), cap 45 GPU-h, raised to 52 for the test (D56). Gates: `docs/gates/G2d_val.md`, `docs/gates/G2d_test.md`.

**Why.** To test the boundary claim on widely used benchmarks with the comparisons fixed in advance. Before any number was seen, the plan fixed:
- the primary metric (BF1 at 1 px);
- the comparisons: ours vs bilinear, vs no upsampling, vs the best fixed method chosen on validation, and vs JAFAR;
- three expectations.

### 8.1 Data and protocol

| Dataset | Task, classes | Input | Chips train / val / test | One image per chip (label-free rule) |
| --- | --- | --- | --- | --- |
| Fields of The World (FTW) | background, field, field boundary | S2 B4, B3, B2, B8 | 4,000 / 1,000 / 2,000 | of two dates, the lower median blue |
| Kuro Siwo | no water, permanent water, flood (benchmark classes, D52) | S1 VV, VH in dB | 4,000 / 1,000 / 2,000 | post-flood image |
| CloudSEN12 | clear, thick cloud, thin cloud, shadow | S2 L2A, 12 bands | 4,000 / 535 / 975 | single image |
| PASTIS | background + 18 crop types | S2 L2A, 10 bands | 1,455 / 482 / 496 | June–August date with ≥ 99% valid pixels, lowest median blue |

- **Reading:** GEO-Bench-2's "tortilla" container files are read in place (header + parquet index, byte-range reads; `eoup.data.tortilla`, `eoup.data.geobench2`). The 75 GB download adds about 10 files.
- **PASTIS at its native 128 px (D53).** TerraMind interpolates its position encodings to an 8×8 grid. Zero-padding to 224 would add a black frame, a false edge at every chip border that guided upsamplers follow. The window size became a per-task setting, and a smoke test checked that this refactor leaves 18 recorded TerraMind-tiny scores unchanged (D55).
- **One training window per chip,** seeded; this matters only for CloudSEN12's 512-px chips.
- **Conv heads saved at validation and reused on test** (D52), instead of retrained as in D38.
- **Methods:** the full Part 2c set. NAF cannot run at 128 px (kernel 9 × dilation 16 = 144 px, D55); RGB-guided methods cannot run on Kuro Siwo. UPerNet plain and with our features, 1 seed.
- **Upsample Anything on test, head first (D56).** Its output is a normalized weighted average of patch vectors, so applying the linear heads first and then upsampling the scores is exact. A validation dry run had to reproduce the recorded mIoU within 0.05 before this path was used; it matched to 0.001 on all three RGB datasets.

### 8.2 Test results

BF1 (1 px) / mIoU, linear heads, 3 seeds:

| Method | FTW | Kuro Siwo | CloudSEN12 | PASTIS |
| --- | --- | --- | --- | --- |
| No upsampling | 15.3 / 47.0 | 15.2 / 54.5 | 23.4 / 65.0 | 28.1 / 21.8 |
| Perfect patch labels | 23.0 / 58.6 | 28.4 / 80.4 | 33.6 / 86.2 | 35.4 / 54.2 |
| Bilinear | 15.6 / 47.7 | 19.6 / 56.1 | 30.3 / 67.5 | 32.5 / 23.7 |
| Guided filter | 21.0 / 48.3 | 24.9 / 56.7 | 36.5 / 67.9 | 40.2 / 25.1 |
| Joint bilateral (JBU) | 30.0 / 48.3 | 43.3 / **58.5** | 40.3 / 67.7 | 57.7 / 26.1 |
| AnyUp (paper) | 28.5 / 48.5 | — | 41.1 / 68.2 | 53.8 / 25.7 |
| NAF | 25.3 / 48.1 | — | 36.9 / 68.0 | — |
| Upsample Anything | 32.9 / 48.2 | — | 39.3 / 67.0 | 59.9 / 21.0 |
| JAFAR (trained for base) | **36.1** / 48.6 | — | 39.6 / 67.6 | **65.2** / 26.3 |
| FeatUp (trained for base) | 17.1 / 48.1 | — | 34.1 / **68.3** | 34.4 / 24.7 |
| UPLiFT (trained for base) | 16.7 / 48.2 | — | 26.9 / 67.2 | 29.8 / 22.9 |
| Raw bands, linear | 16.1 / 47.7 | 27.9 / 56.9 | 33.7 / 68.0 | 41.0 / 24.3 |
| Raw bands, conv head | 34.0 / **52.4** | **43.8** / 57.7 | **42.6** / 68.2 | 59.2 / **33.2** |
| **Ours (C_base)** | 32.8 / 48.8 | 35.2 / 57.3 | 40.7 / 67.9 | 59.2 / 26.7 |
| Ours, another chip's image | 16.4 / 47.3 | — | 30.4 / 64.6 | 41.2 / 19.6 |
| UPerNet (1 seed) | 50.0 / 55.2 | 44.6 / 58.5 | 49.4 / 70.8 | 63.7 / 33.2 |
| UPerNet + ours (1 seed) | 51.1 / 55.6 | 44.2 / 58.8 | 43.2 / 70.7 | 64.5 / 33.3 |

**Pre-registered comparisons, BF1, 95% paired-bootstrap intervals:**

| Task | vs bilinear | vs no upsampling | vs best fixed (validation choice) | vs JAFAR | vs perfect patch labels |
| --- | --- | --- | --- | --- | --- |
| FTW | +17.2\* [16.8, 17.7] | +17.5\* | −0.1 n.s. (Upsample Anything) | −3.3\* | +9.8\* |
| Kuro Siwo | +15.6\* [14.1, 17.1] | +20.0\* | −8.1\* (JBU) | — | +6.8\* |
| CloudSEN12 | +10.4\* [9.7, 11.0] | +17.3\* | −0.5\* (AnyUp, paper) | +1.1\* | +7.0\* |
| PASTIS | +26.8\* [26.2, 27.4] | +31.1\* | −0.7 n.s. (Upsample Anything) | −6.0\* | +23.8\* |

**What it shows:**
- **The boundary gain over bilinear, the no-upsampling floor and the patch ceiling holds on all four datasets.**
- **Ours is not the best feature upsampler on any of them.**
  - JAFAR leads on FTW and PASTIS;
  - JBU leads on radar;
  - ours ties Upsample Anything (FTW, PASTIS) and is 0.5 behind AnyUp on CloudSEN12;
  - raw bands with a conv head lead or tie everywhere.
- **Expectations:**
  - large gains on FTW and Kuro Siwo: met;
  - smaller gains with false edges on PASTIS: wrong (largest gain; boundary precision 51% → 62%);
  - a tie with JBU on Kuro Siwo: wrong (−8.1).
- **Guidance control:** BF1 drops by 16.4\*, 10.3\* and 18.0\* (FTW, CloudSEN12, PASTIS). mIoU falls below bilinear.
- **mIoU** gains over bilinear are small: +0.5 to +3.0, all significant.
- **FTW's field-boundary class** is never predicted by a linear head (IoU ≤ 0.3; UPerNet 3.5–4.7). BF1 there measures field and background edges.
- **UPerNet + ours vs plain:** +1.1\* BF1 (FTW), +0.8\* (PASTIS), −0.4 n.s. (Kuro Siwo), −6.2\* (CloudSEN12, precision 52% → 39%).

**Validation → test.** The ranking is unchanged, and every verdict keeps its sign; CloudSEN12 vs AnyUp becomes significant (−0.6 → −0.5\*). Kuro Siwo's gain over bilinear grows from +8.6 to +15.6, and ours passes the patch ceiling on test (−2.7 n.s. on validation). Its test chips are other flood events, with three times the share of flood pixels (4.5% vs 1.5%).

**Cost:** 47.75 GPU-h (J20 smoke 1.41, J21 validation 33.35, J22a/J22b test 6.83 + 6.16, run in parallel on two nodes).

## 9. Engineering issues found and fixed

Each issue was reported at the time; none affects the final numbers.

**PANGAEA:**
- It scored the test split after every training run → patched to validate only, unless explicitly unlocked.
- AI4SmallFarms images and masks were misaligned (D17).
- AI4SmallFarms with one class and cross-entropy has zero loss (D19).
- bf16 is spelled `bfp16`, and its mixed-precision path was broken on torch 2.7.
- BioMassters single-date mode read the wrong month.
- Evaluate-only mode reset the split to validation and needs the training config groups.
- Run directories hold failed earlier attempts, which the test scoring must skip (J8 reran 5 decoder test scores).

**TerraMesh:**
- Wrong S1 timestamps in the training metadata (D32).

**Our own bugs:**
- **S1 guidance for the classical filters indexed the batch instead of the bands.** This invalidated the S1-only filter results of J2, which were rerun in J3 (D27).
- **Batched `torch.linalg.solve` on ~10⁵ tiny systems corrupted GPU memory;** replaced by closed-form inverses.
- **Run records took the git commit at the end of a run;** they now take it at the start.
- **Part 2b: forked DataLoader workers shared one GEO-Bench zip handle** and read corrupt data. Caught at once ("Bad magic number"); the job was cancelled after 6 min and the reader now opens one handle per process.
- **Part 2b: the TerraMind-base BioMassters conv heads were launched at 80 epochs** instead of D28's 20. The job was cancelled and the heads rerun (D45, 4.4 GPU-h).
- **Part 2b: `train_heads.py --methods` tried S1-only subsets for image-guided methods** without S1 caches. Fixed by skipping uncached methods; the affected heads were rerun.
- **Part 2d: our PANGAEA config `pastis.yaml` clashed with PANGAEA's own,** so Hydra loaded PANGAEA's, and the two PASTIS UPerNet runs failed in J21. GEO-Bench-2 configs are now named `gb2_<task>.yaml`; the runs moved into the test job.
- **Part 2d: the guidance control's validation records were overwritten by its test records** (same run id; run ids carry no split). No number was lost, because validation was committed. The records were restored from git under step 2b.C, and the test script no longer writes validation records for other methods (D57).
- **Part 2d: NAF cannot run on 128-px chips** (its attention window is 144 px); reported as "—" for PASTIS (D55).

**Budget overrun in Part 2d:** J21 cost 33.4 GPU-h against an estimate of ≈ 27, because two GPUs sat idle for about 2 hours while the last chains ran. The test was packed onto two nodes in parallel and stayed within the raised cap (47.75 of 52).

**Budget overrun in Part 1:** Upsample Anything's per-image fitting ran 2.4× slower than estimated. J2 hit its time limit; lost runs were recovered in J3 and the BioMassters conv heads trained for 20 instead of 80 epochs (D28).

## 10. Compute

| Part | Jobs | Billed GPU-h | Cap |
| --- | --- | --- | --- |
| Setup + Part 1 | J1 (incl. 2 failed attempts), J2, J3 | 12.6 | 15 |
| Part 2 | J4 (smoke), J5 (training), J7 (test), J8 (decoder fix) | 20.0 | 30 |
| Part 2b, A + B (validation) | J9 (smoke), J10 (incl. a cancelled attempt), J13, J14 | 27.2 | 25 |
| Part 2b, C (TerraMind-base, validation) | J11 (smoke), J12, J15 | 37.6 | 65 |
| Part 2b, test (A, B and C) | J16 | 22.7 | (in A–C) |
| Part 2c (TerraMind-base boundary study) | J17 (smoke), J18 (validation), J19 (test) | 32.8 | 65 |
| Part 2d (GEO-Bench-2) | J20 (smoke), J21 (validation), J22a + J22b (test) | 47.8 | 52 (raised from 45, D56) |
| **Total** | | **200.7** (≈ 3,210 core-h) | |

- Part 2b stayed within its 103 GPU-h total (87.5). Package A + B overran its own share by 2.2 GPU-h, because Upsample Anything's test-time fits on 1,000 SA-crop chips took 2 h.
- Downloads, data preparation and figures ran on the login node at no GPU cost.
- The shared account (80,000 core-h) had about 930 core-h left on 2026-12-03, for the whole group until 2027-06-30. The quota display may not yet include the last test jobs.

## 11. Conclusions, limitations and future work

**Findings:**
1. **Headroom exists.** Bilinear upsampling of frozen TerraMind features leaves large headroom on flood mapping, marine pollution, burn scars and biomass, but not on thin field boundaries.
2. **Released natural-image upsamplers transfer only weakly**, though they do use the image.
3. **A trained, modality-aware upsampler is the best feature upsampler on flood mapping (Sen1Floods11)**, for both TerraMind-tiny and TerraMind-base. With S2 guidance it beats bilinear, classical filters, released upsamplers and literature upsamplers retrained for the encoder, with very large boundary-F1 gains.
4. **Its boundary gain over bilinear and over any upsampling-free prediction transfers; its lead does not.** On six new datasets it never saw (two GEO-Bench, four GEO-Bench-2), BF1 rises over bilinear everywhere. It exceeds the perfect-patch ceiling on five of the six (not SA-crop), including a pre-registered test on four. But on all six, another method matches or beats it: JAFAR retrained for TerraMind-base on field boundaries, crop parcels and cashew; joint bilateral upsampling on radar floods; Upsample Anything ties it at a much higher cost per image.
5. **Boundary F1, not mIoU, separates the methods.** mIoU gains over bilinear are +0.3 to +3.5 on base; BF1 gains are +4 to +37. Upsamplers that tie in mIoU differ by tens of BF1 points.
6. **Raw-band concatenation is a baseline that feature-upsampling papers must report.** For spectrally separable classes such as flood water, the raw pixel values give a linear head most of what an upsampler adds. With a convolutional head, raw-band concatenation is stronger still.
7. **Check every modality before choosing a training objective.** The objective must match properties of the encoder's features for each modality. Magnification consistency fails for S1, and S1-only inputs indeed gained least. Training on S1 alone does not fix this (TerraMind-base).
8. **Multispectral guidance matters** under the winning objective: an RGB-only input layer loses 2.3 mIoU and 10 BF1 on flood mapping (TerraMind-base, validation).
9. **A full decoder dominates for boundaries.** TerraMind-base + UPerNet draws sharper boundaries than our linear head on every dataset. Our features add at most about 1 BF1 to it, and cost 6 BF1 on CloudSEN12.

**Limitations:**
- one encoder family (TerraMind tiny and base);
- trained literature upsamplers were capped at run A's compute: FeatUp reached only 30% of its default length, and LoftUp was not trained;
- the RGB-vs-multispectral ablation under objective A was run on TerraMind-base only;
- the conv-head comparison (step 2.12a) was not run on TerraMind-base;
- BF1 became the lead metric after the Part 2b test; only the four GEO-Bench-2 comparisons were pre-registered;
- the GEO-Bench-2 datasets use one image per chip (label-free rules), not their time series; on FTW no linear head predicts the field-boundary class; NAF cannot run on PASTIS;
- the GEO-Bench and GEO-Bench-2 datasets were not checked for overlap with the training tiles;
- the cashew test split has only 50 chips, and on cashew the decoder, not feature resolution, decides the score;
- 60k instead of 100k training steps;
- 1-seed decoder references on tiny and on GEO-Bench-2 (3 seeds on the Part 2c tasks);
- AI4SmallFarms is uninformative for linear heads;
- the BioMassters S1 product is undocumented.

**Future work:**
1. **Transfer to THOR, Prithvi and DOFA.** Train our upsampler on each encoder and test it on the same encoder (the diagonal of an encoder × encoder matrix). Then apply each trained upsampler, frozen, to the other encoders (off-diagonal). The feature-unification layer accepts any feature dimension, so no new parameters are needed. Rough cost: 60–80 GPU-h.
2. **A universal EO upsampler for any EO backbone.** One model trained on several encoders at once (AnyUp's multi-backbone recipe), conditioned on ground-sampling distance and upsampling factor. An image-only-keys variant serves as the encoder-agnostic control. It is evaluated on held-out encoders without new parameters. Rough cost: 40–60 GPU-h on top of item 1.
3. **Why JAFAR leads on field and parcel boundaries,** and whether its components (architecture, objective) combine with our multispectral input.
4. **Fewer false edges:** an objective or regularizer that suppresses edges the encoder's features do not support (burn scars, SA-crop).

Both transfer items need far more compute than the shared account has left (§10).

## Appendix A: where to find things

| What | Where |
| --- | --- |
| Research plan; scoped Part 2, 2b, 2c and 2d plans | `docs/RESEARCH_PLAN.md`, `docs/PART1_PLAN.md`, `docs/PART2_PLAN.md`, `docs/PART2B_PLAN.md`, `docs/PART2C_PLAN.md`, `docs/PART2D_PLAN.md` |
| Decision log (D1–D57) | `docs/decisions.md` |
| Gate reports | `docs/gates/G0.md`, `G1.md`, `G2.md`, `G2b_AB.md`, `G1_base.md`, `G2b_test.md`, `G2c_val.md`, `G2d_val.md`, `G2d_test.md` |
| TerraMind-base boundary report (Part 2c) | `docs/report/base_boundary_report.md` |
| TerraMind-base tables and figures (Parts 2c, 2d) | `results/base_report/` (`scripts/base_report_summary.py`, `scripts/base_report_figures.py`) |
| Data inventory | `docs/data.md` |
| Paper draft, figures, tables | `docs/paper/` |
| Run records, metrics, per-chip counts | `results/runs/`, `results/metrics/`, `results/per_chip/` |
| Gate tables | `results/g0/`, `results/g1/`, `results/g2/`; Part 2b: `results/g2b_ab/`, `results/g1_base/`, `results/g2_base/`, `results/g2b_test/`, `results/g2b_test_base/` |
| Frozen model records | `results/step_2_8_freeze.json` (tiny, run A), `results/step_2_8_freeze_base.json` (base, C_base) |
| Code | `src/eoup/` (data, encoders, upsamplers, baselines, eval), `scripts/` (one per step), `jobs/` |
