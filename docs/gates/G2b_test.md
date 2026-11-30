# Part 2b test report (packages A, B and C)

**Status: test scored once (J16); waiting for the PI.**
- **Scope:** package A+B test approved in D44; package C (TerraMind-base) test approved in D46.
- **Protocol (D38):** saved validation heads, validation filter settings, raw-band conv heads retrained with the validation settings and seeds. Nothing was selected on test.
- **Second test evaluation:** G2's test of run A (J7) is unchanged. These scores are a second, separately reported evaluation (D40).
- **Check:** a validation re-run in the same job reproduced the recorded validation scores exactly (cashew bilinear, JAFAR and run A; MADOS bilinear and C_base).
- **Statistics:** linear heads, 3 seeds, paired bootstrap 95% intervals. `*` means the interval excludes 0. BioMassters is scored in RMSE (negative = better). BF1 = boundary F1 at 1 px.
- **Tables:**
  - `results/g2_base/`: TerraMind-base, five Part 1 tasks; `EOUP_ENCODER=base python scripts/g2_summary.py`;
  - `results/g2b_test/`: TerraMind-tiny, package A, and package B on GEO-Bench;
  - `results/g2b_test_base/`: TerraMind-base on GEO-Bench; `scripts/g2b_test_summary.py`.

## 1. Package A: trained literature upsamplers (TerraMind-tiny, test)

**Gain over bilinear (main metric):**

| Task, subset | JAFAR | FeatUp | UPLiFT | **Run A** |
| --- | --- | --- | --- | --- |
| Sen1Floods11 S2 | +0.75 | +1.08* | +1.67* | **+3.49*** |
| Sen1Floods11 S1+S2 | +0.55 | **+3.04*** | +0.96 | +2.73* |
| MADOS S2 | +1.23 | **+4.31*** | −1.35 | +1.80 |
| BioMassters S2 (RMSE) | **−6.09*** | −2.15* | −5.37* | −5.93* |
| BioMassters S1+S2 (RMSE) | **−5.94*** | −2.16* | −5.09* | −5.58* |
| HLS S2 (secondary) | −2.52* | **+1.18*** | +0.03 | −0.09 |

**Run A against each trained method** (positive = run A better; for RMSE, negative = run A better):

| Task, subset | vs JAFAR | vs FeatUp | vs UPLiFT |
| --- | --- | --- | --- |
| Sen1Floods11 S2 | +2.74* (BF1 +7.5*) | +2.40* | +1.81* |
| Sen1Floods11 S1+S2 | +2.19* | −0.31 | +1.77* |
| MADOS S2 | +0.57 | −2.51 [−5.56, +0.60] | +3.16* |
| BioMassters S2 | RMSE **+0.16*** (JAFAR better) | −3.78* | −0.56* |
| BioMassters S1+S2 | RMSE **+0.36*** (JAFAR better) | −3.43* | −0.50* |
| HLS S2 | +2.43* | **−1.27*** | −0.12 |

**What it means:**
- **Run A is the best upsampler on Sen1Floods11 S2**, in mIoU and in boundaries.
- **FeatUp is the strongest trained method on MADOS and HLS.** On Sen1Floods11 S1+S2 it ties with run A in mIoU, but its BF1 is far lower (+2.5 vs +29.9 over bilinear).
- **JAFAR wins on BioMassters**, though by small margins.
- **G2 condition 3, re-checked against the trained methods** (S2 subset of each primary task, "not significantly worse"):
  - **It fails against JAFAR on BioMassters S2:** run A is 0.16 RMSE worse, and significantly so (on validation: +0.10, n.s.).
  - All other comparisons pass.
  - This is a small effect, 0.3% of the RMSE, but the paper must state it.

## 2. Package B: GEO-Bench (TerraMind-tiny, test)

**Condition-1 rule** (gain over bilinear with its lower bound above the minimum; above 0 against raw-band concat):

| Task | Run A vs bilinear | Minimum | vs raw-band concat (linear) | Pass | BF1 vs bilinear |
| --- | --- | --- | --- | --- | --- |
| m-cashew-plant | +2.76* [2.36, 3.14] | 4.26 | −0.52* | no | +34.7* |
| m-SA-crop-type | +1.83* [1.64, 2.01] | 0.45 | +1.73* | **yes** | +3.4* |

**Test mIoU:**

| Method | cashew | SA-crop |
| --- | --- | --- |
| Bilinear | 27.5 | 27.0 |
| Run A | 30.3 | 28.8 |
| UPLiFT | 29.4 | **29.5** |
| Raw-band concat + conv head | 44.1 | 34.8 |
| TerraMind-tiny + UPerNet | 81.5 | **37.0** |
| UNet from scratch | **95.6** | 33.4 |

The validation result holds:
- Run A transfers to new Sentinel-2 datasets without retraining.
- On SA-crop it passes the condition-1 rule. On cashew it does not: it is just below raw-band concatenation, though far ahead in boundaries.
- UPLiFT beats run A on SA-crop (−0.70*), while run A beats UPLiFT on cashew (+0.84*).

**Cashew caveat:** every linear-head method stays near 30 mIoU, while the decoders reach 81–96. This task is decided by the decoder, not by feature resolution. Its result should be read with that in mind.

## 3. Package C: TerraMind-base, frozen C_base (test)

**C_base against each method (main metric; BF1 in brackets for segmentation):**

| Task, subset | vs bilinear | vs guided | vs joint bilateral | vs raw-band concat (linear) | vs best released |
| --- | --- | --- | --- | --- | --- |
| Sen1Floods11 S2 | +3.48* (+36.5*) | +2.76* | +2.95* | +0.59* (+15.8*) | +2.02* (AnyUp-paper) |
| Sen1Floods11 S1+S2 | +2.83* (+32.8*) | +2.22* | +2.31* | −0.95* | +1.36* (AnyUp-paper) |
| Sen1Floods11 S1 | +1.60* | +1.04* | −0.37* | −0.09 | n/a |
| MADOS S2 | +1.95* | +1.89* | +1.40 | +1.95* | −0.03 (AnyUp-multi) |
| BioMassters S2 (RMSE) | −6.19* | −4.22* | −1.59* | −0.70* | −1.51* |
| BioMassters S1+S2 (RMSE) | −5.82* | −3.96* | −1.25* | −0.25* | −1.13* |
| BioMassters S1 (RMSE) | −0.72* | −0.40* | +0.27* | +0.58* | n/a |
| HLS S2 | +0.30* (+9.1*) | −0.06 | −0.12 | +0.26* | −0.19* |

**G2 conditions on base:**

| Condition | Result | Detail |
| --- | --- | --- |
| 1 | Not met | Passes on Sen1Floods11 S2, BioMassters S2 and BioMassters S1+S2 |
| 2 | Holds | |
| 3 | Holds | |
| 4 | Holds | |
| 5 | Not evaluated | Step 2.12a, our model with a conv head, was not run on base |

**Why condition 1 fails:** Sen1Floods11 S1+S2 and S1 lose to raw-band concatenation (linear). MADOS gains +1.95, but its lower bound (0.19) is below the 0.7 minimum. BioMassters S1 is −0.72, below the 5.0 RMSE minimum.

**Compared with tiny (G2):**
- C_base now beats raw-band concatenation (linear) on Sen1Floods11 S2 (+0.59*) and on MADOS (+1.95*). Tiny run A did not (+0.48 and +0.35, both n.s.).
- On MADOS, C_base also beats raw-band concat with a conv head (+5.9*); tiny run A lost to it by 15.9.
- The pattern is otherwise the same:
  - S1-only subsets are weak (C_base loses to joint bilateral on Sen1Floods11 S1 and BioMassters S1);
  - the conv head on raw bands is far ahead on Sen1Floods11 and BioMassters.

**Decoder references** (TerraMind-base UPerNet, 1 seed; C_base column uses a linear head):

| Task | UPerNet (base) | UNet | C_base |
| --- | --- | --- | --- |
| Sen1Floods11 S1+S2 | 89.8 | 90.0 | 87.2 |
| MADOS | 70.4 | 54.4 | **72.3** |
| HLS | 85.1 | 85.8 | 78.2 |
| AI4SmallFarms | 37.7 | 45.1 | 37.7 |
| BioMassters S1+S2 (RMSE) | 40.1 | 36.8 | 47.9 |

**GEO-Bench with TerraMind-base (D46):**
- **SA-crop:**
  - C_base +1.55* over bilinear, passing the 0.45 minimum; +1.46* vs raw-band concat (linear).
  - It is the best of all linear-head methods (38.45 mIoU), above even the raw-band conv head (37.5).
- **Cashew:**
  - C_base +3.41* over bilinear: below the 4.26 minimum, and −0.61* vs raw-band concat (linear).
  - Boundaries improve by +32.0* BF1.
- **Stronger features:** base features are much stronger on SA-crop (bilinear 36.9 vs tiny's 27.0), so the conv head on raw bands adds little there.

## 4. What it means for the paper

1. **The headline result transfers to a second, larger encoder.** On TerraMind-base:
   - among linear-head methods, C_base gives the largest gain on Sen1Floods11 S2 in mIoU and BF1;
   - its BF1 gains are large on every segmentation task where BF1 is reported (MADOS excluded, D29), though Upsample Anything has higher BF1 on cashew;
   - it beats every released upsampler on Sen1Floods11 and BioMassters;
   - it beats raw-band concatenation (linear) on more tasks than tiny run A did.
2. **Trained literature upsamplers are serious baselines:**
   - FeatUp is competitive on MADOS and HLS;
   - JAFAR is slightly better on BioMassters (a G2 condition 3 failure, 0.16 RMSE);
   - run A remains clearly best on Sen1Floods11.

   The paper should present this as a mixed picture, not as "best everywhere."
3. **GEO-Bench is a generalization result:** the frozen run A helps on two new S2 datasets without retraining. It meets the minimum on SA-crop, not on cashew.
4. **The limitations are unchanged:**
   - S1-only inputs;
   - raw bands with a conv head beat every linear-head method on Sen1Floods11, BioMassters and cashew;
   - decoders remain far ahead on cashew.

## 5. Cost (Part 2b; cap 103 GPU-h)

| Package | Jobs | Billed GPU-h | Cap (D40) |
| --- | --- | --- | --- |
| A + B (validation, test preparation) | J9, J10 (×2), J13, J14 | 27.2 | 25 |
| C (training, validation) | J11, J12, J15 | 37.6 | 65 |
| Joint test (A+B, C, base GEO-Bench) | J16 | 22.7 | (in A–C) |
| **Total** | | **87.5** | **103** |

- **Overrun on A + B (+2.2):** J14's Upsample Anything test fits took 2 h (1,000 SA-crop chips), and J10 was resubmitted after the zip-handle bug.
- **J16:** it ran 5.7 h instead of the ~4.5 h I estimated. The base GEO-Bench chains (caching, heads and conv heads) took up to 4.3 h.
- **Overall:** Part 2b stays within its total cap, with 15.5 GPU-h left.

## 6. Decisions for the PI

1. **Accept these results and write them up:** technical report and paper. This needs no GPU.
2. **Delete the TerraMind-base caches (562 GB in `cache/part1_base`)?** All base numbers are recorded. Re-creating them would take about 8 GPU-h.
3. **Steps 2.11a and 2.12a on base** (shuffled-guidance control; our model with a conv head, which decides condition 5) were not run. They would take ≈ 3–4 GPU-h. Recommend: not needed for the paper's claims.
