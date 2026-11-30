# Gate report: Part 2b, packages A and B (validation)

**Status: validation only; waiting for the PI.** No test split has been touched. Plan: [PART2B_PLAN.md](../PART2B_PLAN.md) (D40).

**Setup:**
- **Encoder:** frozen TerraMind-tiny. **Our model:** run A, frozen since G1 (not retrained).
- **Heads:** linear, 3 seeds. **Statistics:** paired bootstrap over validation chips, 95% intervals; `*` = interval excludes 0. BF1 = boundary F1 at 1 px. BioMassters is RMSE (negative = better).
- **Tables:** `results/g2b_ab/` (`scripts/g2b_ab_summary.py`).

## 1. Package A: trained literature upsamplers (step 2.7, D41)

JAFAR, FeatUp (JBU) and UPLiFT were trained for TerraMind with the authors' code and defaults, on our TerraMesh tiles, capped at run A's training time (167 min on one H100).

| Method | Steps trained | Default | Wall time | Trainable params |
| --- | --- | --- | --- | --- |
| JAFAR | 100,000 | 100,000 | 51 min | 0.58 M |
| UPLiFT | 40,037 | 40,037 | 41 min | 0.68 M |
| FeatUp-JBU | **8,842** | 29,572 | 167 min (cap) | 0.06 M |

FeatUp's objective runs TerraMind and a full-resolution JBU five times per step, so the cap stopped it at 30% of its default epoch.

**Gain over bilinear (validation), main metric:**

| Task, subset | JAFAR | FeatUp | UPLiFT | **Run A** |
| --- | --- | --- | --- | --- |
| Sen1Floods11 S2 | +0.44 | +0.85* | +1.57* | **+3.45*** |
| Sen1Floods11 S1+S2 | +0.50 | +2.01* | +1.43* | **+2.62*** |
| MADOS S2 | −0.00 | **+6.18*** | −0.19 | +3.50* |
| BioMassters S2 (RMSE) | **−6.02*** | −2.12* | −5.34* | −5.92* |
| BioMassters S1+S2 (RMSE) | **−5.86*** | −2.10* | −5.11* | −5.61* |
| HLS S2 (secondary) | −3.07* | **+1.55*** | +0.15 | +0.08 |

**Run A against each trained method (validation; positive = run A better, RMSE sign flipped in the text):**

| Task, subset | vs JAFAR | vs FeatUp | vs UPLiFT | BF1 vs best of the three |
| --- | --- | --- | --- | --- |
| Sen1Floods11 S2 | +3.01* | +2.59* | +1.88* | +11.1* (JAFAR) |
| Sen1Floods11 S1+S2 | +2.12* | +0.61 | +1.18* | +7.7* (JAFAR) |
| MADOS S2 | +3.50* | −2.68 [−6.53, +1.39] | +3.69* | n/a |
| BioMassters S2 | RMSE +0.10 (n.s.) | RMSE −3.81* | RMSE −0.58* | n/a |
| BioMassters S1+S2 | RMSE **+0.25*** (JAFAR better) | RMSE −3.51* | RMSE −0.51* | n/a |
| HLS S2 | +3.15* | **−1.47*** | −0.07 | +0.5 (UPLiFT, n.s.) |

**What it means:**
- **Run A remains the best upsampler on Sen1Floods11**, in mIoU and especially in boundaries (+8 to +33 BF1 over each trained method).
- **The trained methods are much stronger than their released natural-image versions, and each wins somewhere:**
  - FeatUp on MADOS (+6.2 over bilinear vs run A's +3.5; difference not significant) and on HLS;
  - JAFAR on BioMassters (tied with run A on S2, 0.25 RMSE better on S1+S2).
- **G2 condition 3 re-checked with the trained methods** (S2 subset of each primary task, "not worse than"): it still holds on validation. Sen1Floods11: run A better than all. MADOS vs FeatUp: −2.7, n.s. BioMassters S2 vs JAFAR: +0.10 RMSE, n.s.
- **Fairness caveat:** each method keeps its own training objective, which is how the plan defines step 2.7. Our model differs in two ways: its input layers take all S2 bands and S1, and it is trained with objective A. The trained baselines see RGB only.

## 2. Package B: GEO-Bench segmentation (D42)

**Headroom (step 1.7) and G0-rule minimum gains:**

| Task | Chips train / val / test | Patch-perfect ceiling | Gap | Minimum gain (10% of gap) | Primary (gap ≥ 3) |
| --- | --- | --- | --- | --- | --- |
| m-cashew-plant | 1,350 / 400 / 50 | 57.4 | 42.6 | 4.26 | yes |
| m-SA-crop-type | 3,000 / 1,000 / 1,000 | 95.5 | 4.5 | 0.45 | yes |

**Validation, gain over bilinear:**

| Method | cashew mIoU | cashew BF1 | SA-crop mIoU | SA-crop BF1 |
| --- | --- | --- | --- | --- |
| Bilinear (score) | 34.14 | 32.5 | 29.30 | 10.4 |
| Joint bilateral | +2.0 | +16.7 | +1.1 | +2.2 |
| Raw-band concat (linear) | +2.98* | +21.5* | +0.04 | +0.6* |
| AnyUp (multi) | +1.88* | +24.5* | +1.13* | +3.3* |
| NAF | +2.25* | +15.0* | +0.32* | +3.5* |
| Upsample Anything | −1.7 | +31.0 | +0.5 | +2.5 |
| JAFAR | −2.91* | **+32.9*** | +0.62* | +1.7* |
| FeatUp | +1.91* | +2.8* | +2.05* | +1.5* |
| UPLiFT | **+2.68*** | +21.0* | **+2.44*** | **+5.8*** |
| **Run A** (frozen, never trained on these) | +2.40* | +31.8* | +1.74* | +3.5* |
| Raw-band concat + conv head | +16.4 | +34.3 | +8.7 | +3.2 |

(Plain-score rows without `*` are seed means from validation records. The joint bilateral and Upsample Anything intervals are in `gains.csv`.)

**Condition-1-style check** (gain over bilinear above the minimum, and above 0 over raw-band concatenation):
- **SA-crop-type passes:** +1.74 vs minimum 0.45; +1.70* over raw-band concatenation.
- **Cashew fails:** +2.40 is below the 4.26 minimum, and −0.57* vs raw-band concatenation (its BF1 is +10.3* better).
- On both GEO-Bench tasks, UPLiFT (trained for TerraMind) scores slightly higher than run A in mIoU: −0.27* on cashew, −0.70* on SA-crop.

**What it means:** run A transfers to new Sentinel-2 datasets without retraining and helps on both. The trained UPLiFT is at least as good there. As on Sen1Floods11, raw bands with a conv head are far ahead of every linear-head method.

## 3. Problems found and fixed

1. **GEO-Bench reader:** forked DataLoader workers shared the parent's zip handle and read garbage ("Bad magic number"). It now opens one handle per process (test added). The first J10 was cancelled after 6 min (0.42 GPU-h).
2. **Missing S1 caches:** `train_heads.py --methods ...` tried the S1 subset for image-guided methods that have no S1 cache. Sen1Floods11 and BioMassters heads failed in J10 and were rerun in J13. These methods are now skipped where they are not cached.
3. **Job-script exit code:** J13's job script exited 1 after the work had succeeded (a `grep` without matches under `pipefail`). Fixed.
4. **SA-crop-type units:** stored as 8-bit and undocumented; read as reflectance × 255 (D42). Per-band moment matching was tried first and rejected because it saturated 29% of the RGB guidance.

## 4. Cost (Part 2b so far; cap 103 GPU-h, D40)

| Job | Contents | Wall time | Billed GPU-h |
| --- | --- | --- | --- |
| J9 | Smoke, package A | 8.1 min | 0.54 |
| J10 (cancelled) | Zip-handle bug | 6.2 min | 0.42 |
| J10 | A training, A+B caching and heads | 237.5 min | 15.83 |
| J13 | Heads rerun | 12.1 min | 0.81 |
| J11 | Smoke, package C | 5.6 min | 0.37 |
| J12 (running) | Package C, TerraMind-base | — | 16.9 so far |
| **Total** | | | **34.9 of 103** |

Package A + B validation cost ≈ 17.6 GPU-h, against the plan's ≈ 17 + 8 for A + B including test.

## 5. Decisions for the PI

1. **Score test for packages A and B as pre-specified:**
   - **What:** the three trained methods on the five Part 1 tasks; all methods on the two GEO-Bench tasks; UPerNet and UNet references for GEO-Bench through a new PANGAEA config.
   - **Rules:** frozen heads and validation choices, as in D38. This is a second test evaluation and will be reported as such.
   - **Cost:** ≈ 4–6 GPU-h. It can share a node with package C's test, if C goes to test.
2. **Accept the FeatUp result as is (recommended), or give FeatUp its full default length?** The full length would take ≈ 9.4 h on one GPU, beyond the plan's compute-matching rule.
3. **Note the cashew test set:** 50 chips, GEO-Bench's own split. Its test intervals will be wide.
