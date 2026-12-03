# Part 2d test: four GEO-Bench-2 datasets on TerraMind-base

**Status:** test scored once, 2026-12-03, with every choice made on validation (D38 rules; PI approval D56).

**Validation gate:** [G2d_val.md](G2d_val.md). **Tables:** `results/base_report/summary_test.md`, `scores_test.csv`,
`gains_test.csv`, `val_vs_test.csv`. **Figures:** `results/base_report/fig_bf1_test.png`, `fig_bf1_vs_miou_test.png`
(now with the four new datasets as a second row).

## 1. What ran

| Job | What it did, in plain words | Wall time | Billed GPU-h |
| --- | --- | --- | --- |
| J22a | CloudSEN12 test caches and Upsample Anything fits (3 GPUs); Kuro Siwo test, every method; the two PASTIS UPerNet runs (train, then score on validation and test); CloudSEN12 every method; Upsample Anything check, then its test score | 1 h 42 | 6.83 |
| J22b | FTW test caches and Upsample Anything fits (3 GPUs); PASTIS caches, fits and every method; FTW every method; Upsample Anything check, then its test score | 1 h 32 | 6.16 |
| **Part 2d total** | J20 smoke 1.41 + J21 validation 33.35 + J22 12.99 | | **47.75 of 52** |

**Nothing failed.** The two nodes ran in parallel, so the test took about 2 hours, not about 4.

**Upsample Anything, scored "head first" (D56).** First the fast path was run on validation and compared with the recorded validation mIoU. It matched to 0.001 on all three RGB datasets (FTW 47.13, CloudSEN12 68.32, PASTIS 21.27). So test was scored that way.

**Bug found (D57).** Scoring the guidance control on test overwrote its validation records. Both used the same file names: the run id has no split. No number was lost, because validation had been committed. The records are restored under a separate name, and the code is fixed.

## 2. Results (test; boundary F1 at 1 px / mIoU, linear heads, 3-seed means)

"—" means the method cannot run: RGB-guided methods on radar (Kuro Siwo), and NAF on 128-px chips (PASTIS).

| Task | No upsampling | Perfect patch labels | Bilinear | Guided filter | JBU | AnyUp (paper) | NAF | Upsample Anything | JAFAR | FeatUp | UPLiFT | Raw bands, linear | Raw bands, conv head | **Ours** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FTW | 15.3 / 47.0 | 23.0 / 58.6 | 15.6 / 47.7 | 21.0 / 48.3 | 30.0 / 48.3 | 28.5 / 48.5 | 25.3 / 48.1 | 32.9 / 48.2 | **36.1** / 48.6 | 17.1 / 48.1 | 16.7 / 48.2 | 16.1 / 47.7 | 34.0 / **52.4** | 32.8 / 48.8 |
| Kuro Siwo (S1) | 15.2 / 54.5 | 28.4 / 80.4 | 19.6 / 56.1 | 24.9 / 56.7 | 43.3 / **58.5** | — | — | — | — | — | — | 27.9 / 56.9 | **43.8** / 57.7 | 35.2 / 57.3 |
| CloudSEN12 | 23.4 / 65.0 | 33.6 / 86.2 | 30.3 / 67.5 | 36.5 / 67.9 | 40.3 / 67.7 | 41.1 / 68.2 | 36.9 / 68.0 | 39.3 / 67.0 | 39.6 / 67.6 | 34.1 / **68.3** | 26.9 / 67.2 | 33.7 / 68.0 | **42.6** / 68.2 | 40.7 / 67.9 |
| PASTIS | 28.1 / 21.8 | 35.4 / 54.2 | 32.5 / 23.7 | 40.2 / 25.1 | 57.7 / 26.1 | 53.8 / 25.7 | — | 59.9 / 21.0 | **65.2** / 26.3 | 34.4 / 24.7 | 29.8 / 22.9 | 41.0 / 24.3 | 59.2 / **33.2** | 59.2 / 26.7 |

**Pre-registered comparisons for ours, boundary F1 (1 px), 95% paired bootstrap intervals over chips; \* = excludes 0.** "Best fixed" is the best classical filter or released upsampler, chosen on validation.

| Task | vs bilinear | vs no upsampling | vs best fixed | vs JAFAR | vs perfect patch labels |
| --- | --- | --- | --- | --- | --- |
| FTW | +17.2\* [16.8, 17.7] | +17.5\* | −0.1 n.s. [−0.5, 0.3] (Upsample Anything) | −3.3\* [−3.7, −2.8] | +9.8\* |
| Kuro Siwo | +15.6\* [14.1, 17.1] | +20.0\* | −8.1\* [−9.1, −7.2] (JBU) | — | +6.8\* |
| CloudSEN12 | +10.4\* [9.7, 11.0] | +17.3\* | −0.5\* [−0.9, −0.1] (AnyUp, paper) | +1.1\* [0.6, 1.6] | +7.0\* |
| PASTIS | +26.8\* [26.2, 27.4] | +31.1\* | −0.7 n.s. [−1.5, 0.1] (Upsample Anything) | −6.0\* [−6.6, −5.3] | +23.8\* |

**mIoU gains of ours over bilinear** are all significant and small: FTW +1.1, Kuro Siwo +1.2, CloudSEN12 +0.5, PASTIS +3.0.

**Guidance control (another chip's image fed to ours):** ours drops on every RGB dataset. Boundary F1 drops by 16.4\*, 10.3\* and 18.0\*; mIoU drops by 1.4\*, 3.3\* and 7.1\* (FTW, CloudSEN12, PASTIS). The sharpening comes from the chip's own image.

### UPerNet (reference only; 1 seed)

| Task | UPerNet BF1 / mIoU | UPerNet + ours | Ours vs plain: BF1; mIoU |
| --- | --- | --- | --- |
| FTW | 50.0 / 55.2 | 51.1 / 55.6 | +1.1\* ; +0.4\* |
| Kuro Siwo | 44.6 / 58.5 | 44.2 / 58.8 | −0.4 n.s. ; +0.3 n.s. |
| CloudSEN12 | 49.4 / 70.8 | 43.2 / 70.7 | −6.2\* ; −0.1 n.s. |
| PASTIS | 63.7 / 33.2 | 64.5 / 33.3 | +0.8\* ; +0.1 n.s. |

PASTIS on validation (newly available): UPerNet 64.8 / 32.6; with ours 65.6 / 32.6.

## 3. Validation vs test

The test confirms validation. The method ranking is the same on every dataset, and every pre-registered verdict keeps its sign and significance, with two exceptions:

- **Kuro Siwo moved most.** Ours vs bilinear grew from +8.6 to +15.6. Ours now beats the perfect-patch-label ceiling (+6.8\*; on validation −2.7 n.s.). JBU's lead grew from 5.8 to 8.1. The test chips are other flood events, with three times more flood pixels (4.5% vs 1.5%). So there are more boundaries to sharpen, which helps every image-guided method.
- **CloudSEN12 vs AnyUp** went from −0.6 n.s. to −0.5\* (now significant, still small).

## 4. What this means

- **The boundary claim holds on four widely used benchmarks.** These are the claims of ours vs bilinear, vs no upsampling, and vs the best prediction without upsampling. The gains are +10 to +27 boundary F1, all significant, on test.
- **Ours is not the best upsampler on these datasets.** JAFAR leads on FTW and PASTIS, by 3 to 6 points. JBU leads on radar by 8 points. Ours ties Upsample Anything on FTW and PASTIS while running in one pass instead of a per-image optimisation, and is within 0.5 of AnyUp on CloudSEN12. Raw bands with a conv head lead or tie everywhere.
- **Inside UPerNet, our features add about 1 point on FTW and PASTIS.** They add nothing on radar and cost 6 points on CloudSEN12.

## 5. Next

1. Fold the four datasets into the boundary report and the paper draft. The framing is the PI's call: "Sharper boundaries than bilinear and the patch ceiling, competitive with the best image-guided methods" fits the data. "Best upsampler" does not.
2. Delete the Part 2d smoke caches and, after the report, the new test caches (as in D51).
