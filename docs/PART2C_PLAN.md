# Part 2c plan: a TerraMind-base report led by boundary F1 (proposed 2026-11-30; waiting for the PI)

## Goal

One report on **frozen TerraMind-base only** (TerraMind-tiny is left out to keep it simple):
- **Segmentation:** boundary F1 (BF1) is the lead metric, with mIoU and F-score next to it.
  - F-score is the pixel F1 per class (Dice), averaged over classes (mF1). For binary tasks, the main class's F1 is also given.
- **Regression (BioMassters):** reported in full in the main results, not in an appendix.
- **Future work** (the PI's step 2; nothing runs here):
  - transfer across EO encoders (THOR, Prithvi, DOFA): within-encoder, then cross-encoder, frozen and with no new parameters;
  - a universal EO upsampler conditioned on ground-sampling distance.

Deliverable: `docs/report/base_boundary_report.md`, a new file. `docs/report/technical_report.md` remains the full record. The paper draft stays unchanged until the PI decides whether the paper takes this framing.

## What exists for TerraMind-base (test, scored once in J16, D46/D47)

| Item | Base status |
| --- | --- |
| Bilinear, guided filter, JBU, AnyUp (×2), NAF, Upsample Anything, raw-band concat (linear, conv) | Test per-chip counts, 3 seeds, 7 tasks |
| Our frozen C_base | Test per-chip counts, 3 seeds, 7 tasks |
| Validation counts for all of the above, plus A_base, V3_base (RGB-only), S1_base | Yes |
| Trained literature upsamplers (JAFAR, FeatUp, UPLiFT) | **Tiny only** |
| Guidance control (step 2.11a), our model + conv head (2.12a) | **Not run on base** (D47) |
| Decoder references | mIoU/RMSE only, from the PANGAEA evaluator: **no BF1**. Base UPerNet exists for the 5 PANGAEA tasks; for GEO-Bench only tiny UPerNet |
| Base feature caches | **Deleted** (D47); rebuilding takes ≈ 8 GPU-h |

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

## Keeping the BF1 emphasis honest

1. **State what was pre-registered.**
   - BF1 has been reported since G0 (D29, 2026-11-24), before any training or test.
   - But G2's success conditions used mIoU/RMSE, and C_base was **selected on mIoU/RMSE**.
   - The report says that leading with BF1 is a framing chosen after the test. The upside: BF1 played no part in selection, so it carries no selection bias.
2. **Show every task and baseline**, including the tasks where ours ties or loses on BF1 (HLS, cashew, SA-crop, Sen1Floods11 S1), and the raw-band conv head.
3. **BF1 at 1 and 2 px**, plus boundary precision and recall separately. This shows whether gains come from finding true edges or from more predicted edges; it matters given the speckle in our features.
4. **Validation → test agreement for BF1**, as for mIoU.
5. **Regression in the main results:** RMSE, MAE, bias, RMSE per biomass quintile and R².
6. **The G2 outcome stays stated:** condition 1 not met on base.
7. **Any new experiment is pre-specified here:**
   - comparisons and metrics are fixed before it runs;
   - validation comes first; test is scored once (D38 protocol);
   - it is reported as a further, separately labelled test evaluation.

## Work items

### R: report from existing results (no GPU)

- **R1. F-score definition fix.**
  - The fix: compute F1_k = 2·TP/(2·TP+FP+FN), which is NaN only when class k is absent from both labels and predictions (the same rule as IoU), plus a unit test.
  - The bug: today a class that is never predicted gets F1 = NaN and drops out of the mean. This inflates mF1 (Upsample Anything on AI4SmallFarms: 71.6 instead of ≈ 43).
  - Per-class F1 has never been reported, so no earlier number changes.
- **R2. `scripts/base_report_summary.py`** (encoder `base`):
  - **Segmentation, every method:** BF1 at 1/2 px, boundary precision and recall, mIoU, mF1, and main-class IoU/F1 for binary tasks.
  - **Regression:** RMSE, MAE, bias, RMSE per quintile, and R² (test target variance from the BioMassters labels, on CPU).
  - **Gains:** over bilinear and of ours over each method, with paired bootstrap 95% intervals.
  - **Output:** `results/base_report/`.
- **R3.** BF1 validation → test table for every method.
- **R4. Figures:**
  - BF1 gain vs mIoU gain over bilinear, one point per method and task;
  - BF1 at 1 vs 2 px;
  - a qualitative figure on base (needs GPU inference; runs in the E4 job).
- **R5. Write the report.** Outline:
  1. summary;
  2. setup and metric definitions;
  3. segmentation results, led by BF1;
  4. where the BF1 gain comes from: precision/recall, tolerance, guidance control, RGB-only ablation (A_base vs V3_base, validation: +10 BF1 for multispectral);
  5. regression;
  6. conv heads and full decoders;
  7. trained literature upsamplers;
  8. limitations;
  9. future work;
  10. cost.

### E: experiments (GPU), with comparisons fixed now

| ID | What | Comparisons fixed now (BF1 1 px, mIoU, mF1; RMSE for BioMassters) | Why it matters for this report |
| --- | --- | --- | --- |
| E0 | Rebuild base caches for the subsets E1–E3 need | — | Prerequisite for E1–E3 |
| **E1** | JAFAR, FeatUp, UPLiFT trained for TerraMind-base: D41 protocol, compute cap = C_base's training time (200 min, one H100). Validation heads, gate, then test | Ours vs each, every task with S2 | On tiny they were the closest competitors on boundaries: JAFAR beat ours on cashew BF1 (68.9 vs 66.7), UPLiFT on SA-crop (16.4 vs 13.5), and JAFAR on BioMassters RMSE. Without them, base is compared only against released upsamplers and filters |
| E2 | Guidance control (2.11a) on base, S2 subsets | Ours vs ours with another chip's guidance | Shows the BF1 gain comes from the image |
| E3 | Ours + conv head (2.12a) on base: Sen1Floods11 (3 subsets), HLS, cashew, SA-crop, MADOS, BioMassters S1+S2 | Ours + conv vs raw-band + conv; vs UPerNet-base; cost (G2 condition 5) | Same-head comparison with the BF1 leader (on tiny: 65.9 vs 80.0 BF1, likely unfavourable) |
| E4 | BF1 for existing decoder checkpoints, test, with our scorer: UPerNet-base (5 PANGAEA tasks) and UNet (all) | Linear head on ours vs UPerNet/UNet on BF1 | Do full decoders give sharp boundaries? Cheap; needs no caches |

**Not proposed:**
- **Our features + raw bands in one head.** It is a new method, chosen after seeing test; it goes into the discussion.
- **Boundary IoU.** Needs the prediction maps, which are not stored.
- **Base UPerNet on GEO-Bench.** Instead, GEO-Bench decoder references are dropped from the base report: the existing ones are tiny's, so the report keeps only the encoder-free UNet.

## Options and cost (billed GPU-h)

Estimates are based on these measured jobs:
- J10: tiny literature training plus validation heads, 15.8 GPU-h;
- C_base: 200 min of training;
- J16: base test scoring, 22.7 GPU-h;
- rebuilding the base caches: ≈ 8 GPU-h (D47);
- G2b_test's estimate for 2.11a/2.12a on base: 3–4 GPU-h.

| Option | Contents | GPU-h | Core-h |
| --- | --- | --- | --- |
| **A: minimum** | R1–R5; E4 and the base qualitative figure in one short job. Claims narrowed: trained literature upsamplers cited from tiny, not in the base tables | ≈ 1.5 | ≈ 25 |
| **B: recommended** | A + E0–E3. Jobs: J17 smoke (1), J18 validation: caches, E1 training and validation heads (≈ 24), gate, J19 test: E1–E4 (≈ 10) | ≈ 35 (cap 40 with reserve) | ≈ 560 (640) |
| B without E1 | A + E0, E2, E3 | ≈ 12 | ≈ 190 |

- **Budget:** the account had 3,647 core-h left on 2026-11-30, shared with the group, which used 21,674 core-h this month. Option B takes ≈ 15–18% of that.
- **Why not B without E1:** the cache rebuild dominates its cost, and E1 is the main reason to pay for it. So it is poor value.

**Order:**
1. R1–R3 now (no GPU), whichever option is chosen.
2. Option B continues: smoke → J18 → validation gate (`docs/gates/G2c_val.md`) → PI → J19 → report.
3. Option A continues: one short job (E4 + figure) → report.

## Decisions for the PI

1. **Option A or B**, and a GPU-h cap. I recommend B with a cap of 40 GPU-h. Without E1, the base report cannot compare against trained literature upsamplers, which on tiny beat ours on BF1 on two of the four tasks with boundaries (cashew, SA-crop).
2. **The framing in "Keeping the BF1 emphasis honest":**
   - BF1 is the lead metric, chosen after the test;
   - C_base was selected on mIoU/RMSE;
   - G2 condition 1 was not met on base;
   - all of this is stated in the report.
3. **GEO-Bench decoder references:** drop tiny's UPerNet from the base report (recommended), or train base UPerNet on cashew and SA-crop (+ ≈ 2 GPU-h).
4. **The paper draft:** keep it as is until the report is done, then decide whether the paper switches to the base/BF1 framing.

Once approved, the decisions are recorded as D48 in `docs/decisions.md`.
