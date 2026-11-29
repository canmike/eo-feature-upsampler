# Feature Upsampling for Frozen Earth-Observation Foundation Models: Technical Report (Parts 1–2)

*Project: eo-feature-upsampler · Status: 2026-11-29, after gate G2 · Compute: JURECA-DC (JSC), account hai_1367*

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

**Cost:** 32.6 billed H100 GPU-hours in total: 12.6 for Part 1 and 20.0 for Part 2.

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
- **Decision log.** Every deviation from the plan is logged with date, reason and approver: `docs/decisions.md`, D1–D39.
- **Spending caps** set by the PI: 15 GPU-h for setup + Part 1, and 30 GPU-h for Part 2.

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

## 6. Engineering issues found and fixed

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

**Budget overrun in Part 1:** Upsample Anything's per-image fitting ran 2.4× slower than estimated. J2 hit its time limit; lost runs were recovered in J3 and the BioMassters conv heads trained for 20 instead of 80 epochs (D28).

## 7. Compute

| Part | Jobs | Billed GPU-h | Cap |
| --- | --- | --- | --- |
| Setup + Part 1 | J1 (incl. 2 failed attempts), J2, J3 | 12.6 | 15 |
| Part 2 | J4 (smoke), J5 (training), J7 (test), J8 (decoder fix) | 20.0 | 30 |
| **Total** | | **32.6** (≈ 522 core-h) | |

- Downloads, data preparation and figures ran on the login node at no GPU cost.
- About 4,500 core-h remain on the shared account.

## 8. Conclusions, limitations and future work

**Findings:**
1. **Headroom exists.** Bilinear upsampling of frozen TerraMind features leaves large headroom on flood mapping, marine pollution, burn scars and biomass, but not on thin field boundaries.
2. **Released natural-image upsamplers transfer only weakly**, though they do use the image.
3. **A trained, modality-aware upsampler is the best feature upsampler** we tested for frozen TerraMind. With S2 guidance it beats bilinear, classical filters and released upsamplers. It gives the best linear-head biomass result and very large boundary-F1 gains.
4. **Raw-band concatenation is a baseline that feature-upsampling papers must report.** For spectrally separable classes such as flood water, the raw pixel values give a linear head most of what an upsampler adds. With a convolutional head, raw-band concatenation is stronger still.
5. **Check every modality before choosing a training objective.** The objective must match properties of the encoder's features for each modality. Magnification consistency fails for S1, and S1-only inputs indeed gained least.

**Limitations:**
- one encoder (TerraMind-tiny);
- no trained literature upsamplers (FeatUp, JAFAR, UPLiFT);
- the RGB-vs-multispectral ablation was run only under the losing objective;
- 60k instead of 100k training steps;
- 1-seed decoder references;
- AI4SmallFarms is uninformative for linear heads;
- the BioMassters S1 product is undocumented.

**Next experiments (Part 2b, approved 2026-11-29, D40; [PART2B_PLAN.md](../PART2B_PLAN.md)):**
1. Trained literature upsamplers (JAFAR, FeatUp-JBU, UPLiFT) trained for TerraMind-tiny under run A's compute.
2. Two more Sentinel-2 segmentation datasets from GEO-Bench (m-cashew-plantation, m-SA-crop-type).
3. The whole study redone on TerraMind-base, including the objective-A RGB-only ablation and an S1-only upsampler.

**Future work:**
1. **Transfer to THOR, Prithvi and DOFA.** Train our upsampler on each encoder and test it on the same encoder (the diagonal of an encoder × encoder matrix). Then apply each trained upsampler, frozen, to the other encoders (off-diagonal). The feature-unification layer accepts any feature dimension, so no new parameters are needed. Rough cost: 60–80 GPU-h.
2. **A universal EO upsampler for any EO backbone.** One model trained on several encoders at once (AnyUp's multi-backbone recipe), conditioned on ground-sampling distance and upsampling factor. An image-only-keys variant serves as the encoder-agnostic control. It is evaluated on held-out encoders without new parameters. Rough cost: 40–60 GPU-h on top of item 1.

## Appendix A: where to find things

| What | Where |
| --- | --- |
| Research plan; scoped Part 2 plan | `docs/RESEARCH_PLAN.md`, `docs/PART1_PLAN.md`, `docs/PART2_PLAN.md` |
| Decision log (D1–D39) | `docs/decisions.md` |
| Gate reports | `docs/gates/G0.md`, `G1.md`, `G2.md` |
| Data inventory | `docs/data.md` |
| Paper draft, figures, tables | `docs/paper/` |
| Run records, metrics, per-chip counts | `results/runs/`, `results/metrics/`, `results/per_chip/` |
| Gate tables | `results/g0/`, `results/g1/`, `results/g2/` |
| Frozen model record | `results/step_2_8_freeze.json` |
| Code | `src/eoup/` (data, encoders, upsamplers, baselines, eval), `scripts/` (one per step), `jobs/` |
