# Part 2c plan: a TerraMind-base report led by boundary F1 (approved by the PI 2026-12-01, D48)

## Goal

One report on **frozen TerraMind-base only** (TerraMind-tiny is left out to keep it simple):
- **Segmentation:** boundary F1 (BF1) is the lead metric, with mIoU and F-score next to it.
  - F-score is the pixel F1 per class (Dice), averaged over classes (mF1). For binary tasks, the main class's F1 is also given.
  - Tasks: Sen1Floods11, MADOS, HLS Burn Scars, and the GEO-Bench datasets m-cashew-plant and m-SA-crop-type. GEO-Bench counts as full segmentation datasets, with base decoder references.
- **Regression (BioMassters):** reported in full in the main results, not in an appendix.
- **Decoders:** we test whether the upsampler helps a real decoder (TerraMind-base + UPerNet), not only linear heads.
- **Future work** (the PI's step 2; nothing runs here):
  - transfer across EO encoders (THOR, Prithvi, DOFA): within-encoder, then cross-encoder, frozen and with no new parameters;
  - a universal EO upsampler conditioned on ground-sampling distance.

Deliverable: `docs/report/base_boundary_report.md`, a new file. `docs/report/technical_report.md` remains the full record. The paper draft stays unchanged until the report is done (PI, 2026-12-01).

## What exists for TerraMind-base (test, scored once in J16, D46/D47)

| Item | Base status |
| --- | --- |
| Bilinear, guided filter, JBU, AnyUp (×2), NAF, Upsample Anything, raw-band concat (linear, conv) | Test per-chip counts, 3 seeds, 7 tasks |
| Our frozen C_base | Test per-chip counts, 3 seeds, 7 tasks |
| Validation counts for all of the above, plus A_base, V3_base (RGB-only), S1_base | Yes |
| Trained literature upsamplers (JAFAR, FeatUp, UPLiFT) | Tiny only → **E1** |
| Guidance control (step 2.11a) | Not run on base → **E2** |
| Decoder references | mIoU/RMSE from the PANGAEA evaluator, 1 seed, **no BF1**; GEO-Bench only with tiny UPerNet → **D** |
| Base feature caches | Deleted (D47) → **E0** |

The per-chip files hold full confusion matrices and boundary counts at 1 and 2 px. So mF1, BF1 at 2 px, boundary precision/recall, MAE, bias and error by biomass quantile can all be computed with paired bootstrap intervals **without any GPU work**.

## Preview: base test from existing counts (CPU; 3-seed means, linear heads)

**Segmentation.** "Best other" = best other linear-head method by BF1.

| Task, subset | BF1 bilinear | **BF1 ours** | BF1 best other | BF1 raw-band + conv | mIoU ours (bilinear) | mF1 ours (bilinear) |
| --- | --- | --- | --- | --- | --- | --- |
| Sen1Floods11 S2 | 29.7 | **66.3** | 54.5 (UA) | 79.8 | 88.4 (84.9) | 93.6 (91.4) |
| Sen1Floods11 S1+S2 | 29.0 | **61.9** | 59.1 (raw-band) | 79.0 | 87.2 (84.4) | 92.9 (91.1) |
| Sen1Floods11 S1 | 20.7 | 44.6 | 44.8 (JBU) | 47.6 | 80.6 (79.1) | 88.6 (87.5) |
| HLS Burn Scars | 16.0 | 25.1 | 25.2 (AnyUp-paper) | 23.0 | 78.2 (77.9) | 86.6 (86.4) |
| GEO-Bench cashew | 34.5 | 66.5 | 68.6 (UA; mIoU 27.1 < bilinear) | 73.4 | 34.2 (30.7) | 48.3 (44.8) |
| GEO-Bench SA-crop | 12.1 | 16.2 | 17.3 (guided filter) | 13.0 | 38.5 (36.9) | 53.7 (52.1) |
| MADOS | — | — | — | — | 72.3 (70.3) | 86.4 (84.7) |

**Regression** (BioMassters, Mg/ha):

| Subset | Bilinear RMSE / MAE | **Ours** | Best other linear-head | Raw-band + conv |
| --- | --- | --- | --- | --- |
| S2 | 54.95 / 36.26 | **48.76 / 30.26** | 49.46 / 31.68 (raw-band) | 42.11 / 24.34 |
| S1+S2 | 53.68 / 35.38 | **47.86 / 29.85** | 48.11 / 30.95 (raw-band) | 39.64 / 22.50 |
| S1 | 58.15 / 38.93 | 57.44 / 37.46 | 56.86 / 37.73 (raw-band) | 51.28 / 31.38 |

**How to read it:**
- **BF1 rises over bilinear on every task with boundaries:** +4 to +37 points.
- **Where ours leads, among linear-head methods:**
  - It has the highest BF1 only on Sen1Floods11 S2 and S1+S2.
  - It ties with JBU (Sen1Floods11 S1) and with AnyUp-paper/JBU (HLS).
  - It is behind Upsample Anything on cashew, and behind four methods on SA-crop.
  - Raw bands with a conv head lead BF1 on Sen1Floods11 and cashew.
- **Why both metrics must be shown:** Upsample Anything has the best cashew BF1 but an mIoU below bilinear.
- **mF1 ranks methods like mIoU.** Per class, F1 = 2·IoU/(1+IoU). mF1 adds comparability with the literature, not new information.
- **MADOS:** no BF1 (D29). The test labels have 452 boundary pixels in 48 of 728 chips, and every method scores 4–10.
- **Regression:**
  - Ours is the best linear-head method on S2 and S1+S2.
  - Its gain comes mostly from the lowest-biomass quintiles: on S2, RMSE in q0 drops from 36.9 to 25.5 and in q1 from 45.6 to 36.7.
  - In q3 it is slightly worse than bilinear (35.1 vs 33.7).
  - Bias is about 0 for every method.
  - S1 stays weak.

## Keeping the BF1 emphasis honest (approved)

1. **State what was pre-registered.**
   - BF1 has been reported since G0 (D29, 2026-11-24), before any training or test.
   - But G2's success conditions used mIoU/RMSE, and C_base was **selected on mIoU/RMSE**.
   - The report says that leading with BF1 is a framing chosen after the test. The upside: BF1 played no part in selection, so it carries no selection bias.
2. **Show every task and baseline**, including the tasks where ours ties or loses on BF1 (HLS, cashew, SA-crop, Sen1Floods11 S1), and the raw-band conv head.
3. **BF1 at 1 and 2 px**, plus boundary precision and recall separately.
4. **Validation → test agreement for BF1**, as for mIoU.
5. **Regression in the main results:** RMSE, MAE, bias, RMSE per biomass quintile and R².
6. **The G2 outcome stays stated:** condition 1 not met on base.
7. **New experiments are pre-specified here:**
   - comparisons and metrics are fixed in the table below before anything runs;
   - validation comes first; test is scored once (D38 protocol);
   - each is reported as a further, separately labelled test evaluation.

## Work items

### R: report (CPU)

- **R1. F-score definition fix.**
  - The fix: compute F1_k = 2·TP/(2·TP+FP+FN), which is NaN only when class k is absent from both labels and predictions (the same rule as IoU), plus a unit test.
  - The bug: today a class that is never predicted gets F1 = NaN and drops out of the mean, which inflates mF1 (Upsample Anything on AI4SmallFarms: 71.6 instead of ≈ 43).
  - Per-class F1 has never been reported, so no earlier number changes.
- **R2. `scripts/base_report_summary.py`** (encoder `base`):
  - **Segmentation, every method:** BF1 at 1/2 px, boundary precision and recall, mIoU, mF1, and main-class IoU/F1 for binary tasks.
  - **Regression:** RMSE, MAE, bias, RMSE per quintile, and R².
  - **Gains:** over bilinear and of ours over each method, with paired bootstrap 95% intervals.
  - **Output:** `results/base_report/`.
- **R3.** BF1 validation → test table for every method.
- **R4. Figures:**
  - BF1 gain vs mIoU gain over bilinear;
  - BF1 at 1 vs 2 px;
  - a qualitative figure on base, rendered in J19.
- **R5. Write the report.** Outline:
  1. summary;
  2. setup and metric definitions;
  3. segmentation results, led by BF1;
  4. where the BF1 gain comes from: no-upsampling floor, precision/recall, tolerance, guidance control, RGB-only ablation;
  5. regression;
  6. decoders;
  7. trained literature upsamplers;
  8. limitations;
  9. future work;
  10. cost.

### E: experiments (GPU); comparisons fixed now

Metrics for every comparison: BF1 at 1 px (segmentation, except MADOS), mIoU and mF1; RMSE for BioMassters. Paired bootstrap over chips, 3 seeds.

| ID | What | Comparisons |
| --- | --- | --- |
| E0 | Base caches: the tiny caches' inputs (same windows, seed and sampled pixels) are hard-linked, and only the base features are recomputed | — |
| E1 | JAFAR, FeatUp, UPLiFT trained for TerraMind-base: D41 protocol; compute cap = C_base's training time (200 min, one H100). Validation heads, gate, then test | Ours vs each, every task and subset with S2 |
| E2 | Guidance control (2.11a) on base, S2 subsets | Ours vs ours with another chip's guidance |
| **E5** | **No upsampling:** a linear head on nearest-neighbour features, i.e. one prediction per 16-px patch copied to its pixels. 3 seeds, validation then test. Also, from labels only: the best patch-level prediction (perfect patch labels, nearest), next to step 1.7's bilinear ceiling | Every method vs no upsampling; the BF1 that any patch-level prediction can reach |
| **D** | **Decoders (plan step 2.12(b)), three arms with identical PANGAEA training, 3 seeds:** (1) TerraMind-base + UPerNet; (2) UPerNet + standardized raw bands; (3) UPerNet + our frozen C_base features | (3) vs (1) and (3) vs (2). Also UPerNet vs the linear head on ours |

**D details:**
- **Tasks:** Sen1Floods11 S2 and S1+S2, MADOS, HLS, cashew, SA-crop, and BioMassters S1+S2 (20 epochs for all arms; PI). The other tasks use PANGAEA's 80 epochs.
- **Where the features join:**
  - UPerNet fuses its pyramid at 1/4 resolution (56×56). That map is upsampled bilinearly to 224.
  - The extra full-resolution features (raw bands, or our 224×224 features of the encoder's last layer) are concatenated to it before UPerNet's 1×1 classifier.
  - Because the classifier is linear, this equals UPerNet's own output plus a jointly trained linear head on the extra features.
- **Selection:** the best epoch is picked on validation by PANGAEA, as for every decoder.
- **Scoring:** every arm is scored with our scorer on our windows, so it is paired with the linear-head methods. Arm 1 also gives the base UPerNet references for GEO-Bench.
- **G2 condition 5 on base:** decided by D ("or step 2.12(b) improves UPerNet").

**Dropped:**
- **E3** (our model + small conv head, step 2.12a): D answers the decoder question and condition 5.
- **UNet BF1:** UNet uses PANGAEA's normalization and every dataset band, which our caches do not hold. It stays a PANGAEA mIoU/RMSE reference.

**Not run:**
- our features + raw bands in one linear head (a new method, chosen after seeing test);
- Boundary IoU (needs the prediction maps, which are not stored).

## Jobs and cost (billed GPU-h; cap 65, PI 2026-12-01)

| Job | Contents | Estimate |
| --- | --- | --- |
| J17 smoke | E1 (200 steps each, throughput); one D arm-3 epoch + validation scoring; E0 and E5 on one small task | ≈ 2 |
| J18 validation | E0; E1 training (3 × 200 min); D training (63 PANGAEA runs); E1 and E5 validation heads; E2 training features; D validation scoring | ≈ 38 |
| Gate | `docs/gates/G2c_val.md` → PI | — |
| J19 test | E1, E2, E5 and D on test; qualitative figure | ≈ 10 |
| **Total** | | **≈ 50** (reserve to 65) |

These estimates are based on measured runs:
- base UPerNet: 5–57 min per run (step 1.1/1.14 records);
- our upsampler: ≈ 20 ms per 224 window (J16), so arm 3 trains ≈ 2.3× slower than arm 1;
- J10: 15.8 GPU-h for tiny literature training plus validation heads.

**Budget:** the account had 3,647 core-h left on 2026-11-30, shared with the group. Spend is tracked with `python scripts/compute_spend.py --since 2026-12-01T00:00 --cap 65`.

## Decisions (PI, 2026-12-01)

1. Option B, with E1 and the decoder comparison D; cap 65 GPU-h.
2. The honesty framing above.
3. GEO-Bench stays in as full segmentation datasets, with base UPerNet references (D arm 1).
4. The paper draft is unchanged until the report is done.
5. BioMassters decoders run at 20 epochs for all arms.
6. A no-upsampling BF1 is reported (E5).
