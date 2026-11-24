# Part 2 plan (scoped): feature upsampler for frozen TerraMind-tiny

**Budget: under 30 billed GPU-hours for steps 2.1–2.12** (PI, 2026-11-24). That is 7.5 node-hours,
or 480 core-h. The plan keeps the experiments most likely to produce the paper's main result and
drops the rest (listed below). G0 decisions apply:
- objective B first;
- primary tasks Sen1Floods11, MADOS and BioMassters;
- minimum gain over bilinear: Sen1Floods11 1.2 mIoU, MADOS 0.7 mIoU, BioMassters 5.0 RMSE;
- against raw-band concatenation, the interval must lie above 0;
- UPerNet margin 2 mIoU;
- run C added;
- S1 GRD.

## What runs

| Step | What | Where | GPU-h |
| --- | --- | --- | --- |
| 2.1 | ~50k SSL4EO-S12 training tiles (the only TerraMesh source with S1 GRD), balanced by majority land cover, minus the step 1.2 exclusions. Clouds (> 20% cloud or shadow → S1 only) and dates (> 7 days → S1 and S2 never together) as planned. Repacked into a few compact tar shards. | login node | 0 |
| 2.2, 2.3 | Model and objectives A and B, with unit tests. Overfit test on 64 tiles per objective. | code; J4 | |
| 2.4 | Short run (objective B) + linear heads on Sen1Floods11 and MADOS validation | J4 | J4 ≈ 3 |
| 2.5 + 2.6 | **One job, four runs in parallel (one GPU each), same iterations:** A (objective A, random init), B (objective B, random init), C (objective B, AnyUp init), V3 (objective B, random init, S2 RGB input only) | J5 | ≤ 14 |
| eval | Linear heads for the four runs, every task and subset (validation); the G1 checks | J6 | ≈ 3 |
| **G1** | Gate report; stop for approval | | |
| 2.8 | Freeze the chosen run (checksum) | | |
| 2.9–2.12 | Test. Linear heads: ours, bilinear, the two filters, raw-band concatenation (linear and conv), E0 (both weight files), NAF, Upsample Anything (primary segmentation tasks, D23). Saved Part 1 linear heads are reused. Plus: the random-guidance control (2.11a); our upsampler + conv head on Sen1Floods11 S1+S2 and MADOS (2.12a); UPerNet and UNet from the Part 1 checkpoints. | J7 | 6–8 |
| **G2** | Gate report; stop for approval | | |
| | Reserve | | ≈ 3 |

- **Iterations.** The target is AnyUp's released schedule: 100k steps, batch 4, AdamW at lr 2e-4 with weight decay 1e-5, constant learning rate. After J4 measures throughput, I fix the step count so that J5 fits in ≤ 3.5 h. If that falls below 100k, I log it as a decision.
- **Why four parallel runs.** dc-hwai bills whole nodes, so the four GPUs cost the same whether one or four runs train. Running V3 in parallel with objective B, instead of after step 2.5, saves a second training job.
- **Run selection** (step 2.5 rule): the highest mean validation score over the primary tasks; ties within the 95% interval go to A, then B, then C. V3 replaces V1 if it is within V1's interval (step 2.6 rule).

## Dropped (restored only if the reserve allows)

1. **2.6 V2** (one input layer on stacked S1+S2 bands).
2. **2.7 literature upsamplers trained for TerraMind** (FeatUp, JAFAR, UPLiFT). G2 condition 3 is checked against E0, NAF and Upsample Anything only. This is the main gap a reviewer will see.
3. **The G1 fallback** (separate S1-only and S2-only upsamplers).
4. **Three seeds for the UPerNet and UNet references.** One seed: the Part 1 checkpoints evaluated on test. The BioMassters UPerNet reference runs only if it fits in J7's idle GPU time.
5. **2.11(b)** (Sen1Floods11 split by S1–S2 acquisition gap): only if the dates are available without extra downloads.
6. **2.12(b)** (UPerNet + our features), and **2.13**.

## Model details (decided now; logged in decisions.md)

- **Input layers.**
  - S2: a 1×1 conv (no bias) over TerraMesh's 12 S2L2A bands. S1: a 1×1 conv over VV and VH. Both output 128 channels, like AnyUp's RGB layer; the rest of AnyUp stays unchanged.
  - Inputs are standardized with TerraMind's pretraining statistics, as for the encoder.
  - Bands a dataset lacks are set to 0. This equals dropping them, because the conv has no bias.
  - During training, S2 bands are randomly reduced to the band sets of the evaluation datasets, so the layer works with 4 to 12 bands.
- **Merging.** S1 and S2 layer outputs are averaged per pixel, leaving out cloudy pixels (SEnSeIv2 classes 3–5) and missing data.
- **Loss masking.** Target patches with more than half invalid pixels are left out of the loss.
- **V3** takes the step 1.9 RGB image, ImageNet-normalized: exactly AnyUp's input, retrained on TerraMind features.
