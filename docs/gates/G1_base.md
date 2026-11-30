# Gate report: G1-base (Part 2b package C, TerraMind-base, validation)

**Status: validation only; waiting for the PI.** No test split has been touched. Plan: [PART2B_PLAN.md](../PART2B_PLAN.md) (D40, D43).

**Setup:**
- **Encoder:** frozen TerraMind-base (768-d features).
- **Training:** four objective-A runs trained on one node, 60k steps each (189–200 min):

  | Run | Init | Input | Training data |
  | --- | --- | --- | --- |
  | A_base | random | S1 + S2 | S2 or S1+S2 |
  | C_base | AnyUp (multi-backbone) | S1 + S2 | S2 or S1+S2 |
  | V3_base | random | S2 RGB only | S2 or S1+S2 |
  | S1_base | random | S1 + S2 | S1 only |

- **Heads, statistics:** linear heads, 3 seeds. Paired bootstrap over validation chips, 95% intervals. `*` means the interval excludes 0. BioMassters is scored in RMSE (negative = better). BF1 = boundary F1 at 1 px.
- **Tables:** `results/g1_base/`, from `EOUP_ENCODER=base python scripts/g1_summary.py`.

## 1. Selection (steps 2.5 and 2.6 rules, mean normalized gain over bilinear)

| Comparison | Run | Mean [95% CI] | Difference to the better run |
| --- | --- | --- | --- |
| 2.5: A vs C | A_base | 1.71 [0.95, 2.45] | −0.23 [−0.42, −0.07]* |
| | **C_base** | **1.94** [1.17, 2.69] | — |
| 2.6: V3 vs chosen | V3_base | 1.38 [0.40, 2.39] | −1.09 [−1.45, −0.73]* |
| S1-only fallback vs chosen (S1 subsets) | S1_base | 0.54 [0.25, 0.87] | −0.10 [−0.16, −0.05]* |

**Chosen run: C_base** (AnyUp initialization). With tiny, the random-init run A won instead.

**C_base vs A_base, per task:**

| Task, subset | Difference |
| --- | --- |
| Sen1Floods11 S2 | +0.42* mIoU |
| Sen1Floods11 S1+S2 | +0.20* mIoU |
| MADOS | +0.60 mIoU (n.s.) |
| BioMassters S2 | −0.19* RMSE |
| HLS | −0.09 mIoU (n.s.) |

The margins are small but consistent.

## 2. G1 condition: C_base vs bilinear and both filters (primary tasks, main metric)

| Task, subset | vs bilinear | vs guided filter | vs joint bilateral | Pass |
| --- | --- | --- | --- | --- |
| Sen1Floods11 S2 | +3.60* | +3.00* | +3.04* | yes |
| Sen1Floods11 S1+S2 | +2.77* | +2.11* | +2.20* | yes |
| Sen1Floods11 S1 | +1.35* | +0.59* | **−0.42*** | no |
| MADOS S2 | +3.25* | +1.60 (n.s.) | +1.48 (n.s.) | no (n.s.) |
| BioMassters S2 (RMSE) | −6.12* | −4.18* | −1.55* | yes |
| BioMassters S1+S2 (RMSE) | −5.79* | −3.96* | −1.27* | yes |
| BioMassters S1 (RMSE) | −0.73* | −0.36* | **+0.34*** | no |

**The pattern is the same as with tiny (G1, D37):**
- The condition holds on every subset that contains S2, except MADOS against the filters, where the gain is positive but not significant.
- It fails on both S1-only subsets, against joint bilateral.

## 3. What the extra runs answer

1. **Step 2.6, open since G1, is now answered under objective A:** multispectral input beats RGB-only.
   - The clean comparison is A_base vs V3_base (same init and objective; only the input layer differs).
   - A_base is better on 5 of 6 subsets:

     | Task, subset | A_base vs V3_base |
     | --- | --- |
     | Sen1Floods11 S2 | +2.32* mIoU, +10.0* BF1 |
     | Sen1Floods11 S1+S2 | +1.73* mIoU, +8.3* BF1 |
     | HLS | +0.75* mIoU |
     | BioMassters S2 | −0.61* RMSE |
     | BioMassters S1+S2 | −0.49* RMSE |
     | MADOS | +0.28 mIoU (n.s.) |

   - This supports the "modality-aware" claim. Under objective B with tiny, the two input variants tied.
2. **The G1 fallback does not fix S1.** S1_base is trained on S1 inputs only, yet it is slightly worse than C_base on the S1 subsets (−0.10* normalized gain).
   - It also collapses on S2 tasks, as expected (MADOS −9.0* vs bilinear).
   - The S1-only shortfall therefore stays a limitation; an S1-specialized upsampler does not remove it.
3. **Comparison with raw-band concatenation** (linear head; the G2 condition 1 check, validation preview):

   | Task, subset | C_base vs raw-band concat |
   | --- | --- |
   | Sen1Floods11 S2 | +0.65* mIoU, +14.8* BF1 |
   | Sen1Floods11 S1+S2 | −0.92* mIoU |
   | MADOS | +3.57* mIoU |
   | BioMassters S2 | −0.65* RMSE |
   | BioMassters S1+S2 | −0.20* RMSE |

   On tiny, run A lost to raw-band concatenation on Sen1Floods11 S2. With base features, C_base now wins on that subset.

## 4. Problems found

1. **My mistake in J12:** the BioMassters raw-band conv heads ran for 80 epochs instead of D28's 20.
   - J12 was cancelled near its time limit, and J15 (4.42 GPU-h) re-ran the BioMassters heads with 20 epochs.
   - J15's records replace J12's BioMassters records.
   - All non-BioMassters results come from J12 and are unaffected (D45).
2. **The base feature caches are large** (~400–500 GB in `cache/part1_base`). They are needed for the test. They will be deleted after the test unless you want them kept.

## 5. Cost (Part 2b; cap 103 GPU-h, D40)

| Package | Jobs | Billed GPU-h | Cap |
| --- | --- | --- | --- |
| A + B | J9, J10 (×2), J13, J14 (running) | ≈ 22.4 so far | 25 |
| C | J11, J12, J15 | 37.6 | 65 |
| **Total** | | **60.0 so far** | **103** |

The account had 3,647 core-h left on 2026-11-30, about 228 GPU-h, shared with the group.

## 6. Decisions for the PI

1. **Freeze C_base and score test.** The step 2.5 rule selects it.
   - **Test setup:** the same protocol as J7 (D38): saved validation heads, validation filter settings, all baselines on base, and the TerraMind-base UPerNet references.
   - **Same job:** the A+B test you approved (D44).
   - **Cost:** ≈ 16–20 GPU-h. Part 2b would end at ≈ 80 of 103.
2. **Report the S1-only shortfall and MADOS vs the filters (n.s.) as limitations**, as at G1. The fallback has now been tried (S1_base) and does not help, so I propose no further training.
3. **Optional, ≈ 2 GPU-h:** also evaluate C_base on the two GEO-Bench tasks. The plan does not include this. Recommend: no, unless the paper needs base on GEO-Bench.
