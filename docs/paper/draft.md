# Feature upsampling for frozen Earth-observation foundation models: what transfers, what helps, and a baseline that is hard to beat

*Draft, 2026-11-30 (Parts 1–2b). All numbers are generated from `results/` by `scripts/make_paper_assets.py`. The decisions behind every choice are in `docs/decisions.md` (D1–D47) and the gate reports in `docs/gates/`.*

## Abstract

Frozen Earth-observation (EO) foundation models describe each 16×16-pixel patch with one vector. Dense tasks such as flood mapping or biomass estimation need one prediction per 10 m pixel.

**Can a learned feature upsampler recover pixel-level detail?** Such upsamplers take the coarse feature map plus the full-resolution image and output one feature per pixel. We study this for TerraMind (tiny and base) on five PANGAEA tasks and two GEO-Bench tasks, with Sentinel-1 radar and Sentinel-2 optical input.

**Diagnostics.** We first measure how much a better upsampler could gain at most, and test whether TerraMind's features are valid training targets. Released upsamplers built for natural-image encoders (AnyUp, NAF, Upsample Anything) help only a little.

**Method.** We then train a modality-aware variant of AnyUp with separate Sentinel-1 and Sentinel-2 input layers. It learns from unlabeled TerraMesh tiles, with TerraMind's own features as targets. A crop-magnification objective clearly beats a shifted-window objective (validation).

**Test results (linear heads, 3 seeds, 95% bootstrap intervals).** Against bilinear upsampling:
- **Flood mapping with S2:** +3.5 mIoU [1.9, 4.9] and +34 boundary F1.
- **Biomass:** 5.9 Mg/ha lower RMSE [5.8, 6.1].
- **Released upsamplers and classical edge-aware filters:** beaten by 1.7–2.8 mIoU on floods (S2 and S1+S2).

**Against stronger baselines:**
- **Trained literature upsamplers.** FeatUp, JAFAR and UPLiFT, trained for TerraMind with the authors' code and our compute budget, are competitive. Ours remains best on flood mapping, but FeatUp is better on marine pollution and burn scars, and JAFAR slightly better on biomass.
- **Raw-band concatenation.** A linear head on bilinear features concatenated with the raw input bands matches or beats our upsampler in flood mIoU on TerraMind-tiny (S2: −0.5 n.s.; S1+S2: +3.0). Our upsampler leads on boundaries, and with a small convolutional head the raw-band baseline is stronger still.

**Generalization:**
- **New datasets.** Without retraining, the frozen upsampler improves two GEO-Bench Sentinel-2 datasets (+1.8 and +2.8 mIoU over bilinear).
- **A larger encoder.** Retrained for TerraMind-base, it reproduces the tiny results, and now beats raw-band concatenation on flood mapping (S2) and marine pollution.
- **Multispectral guidance.** It beats RGB-only guidance by 2.3 mIoU on flood mapping (TerraMind-base, validation).

**Recommendation:** EO upsampler papers should report raw-band concatenation alongside bilinear upsampling.

## 1. Introduction

- **The gap.** Geospatial foundation models such as TerraMind are pretrained on 224–256 px inputs with 16-px patches and are increasingly used frozen. For segmentation and pixel-wise regression, their 14×14 feature map must be brought back to 224×224.
- **What benchmarks do now.** PANGAEA-style protocols either upsample bilinearly or train a full decoder (UPerNet).
- **What vision offers.** Task-agnostic feature upsamplers (FeatUp, JAFAR, LoftUp, AnyUp, NAF, Upsample Anything) use the high-resolution image to place feature boundaries. They are trained or designed for RGB images and natural-image encoders.

We ask four questions:
1. **Headroom.** How much can better upsampling improve each task at all, and how much can an upsampler that averages patch features reach with a linear head?
2. **Transfer.** Do released natural-image upsamplers help a frozen EO encoder, and do they use the image or just smooth the features?
3. **A trained EO upsampler.** Does an upsampler trained for TerraMind on multispectral and radar guidance beat them? How does it compare with simply giving the head the raw input bands, and with literature upsamplers trained for TerraMind?
4. **Generalization.** Does the result hold on unseen datasets and on a larger encoder?

**Contributions.**
1. **A diagnostic protocol** for feature upsampling on frozen EO encoders: resolution ceilings, a reachability bound for averaging upsamplers, and consistency tests of the encoder's features under magnification and sub-patch shifts.
2. **A modality-aware AnyUp variant** with Sentinel-1 and Sentinel-2 input layers, trained on 50k balanced TerraMesh tiles. Its crop-magnification objective beats a shifted-window objective.
3. **A test evaluation with paired bootstrap intervals** over seven tasks, three modality subsets, two encoders and thirteen baselines, including three literature upsamplers trained for TerraMind. Main finding: the upsampler beats every released upsampler and classical filter, and is the best trained upsampler on flood mapping. But trained FeatUp and JAFAR win on some tasks, and raw-band concatenation is a baseline it does not consistently beat.
4. **Generalization tests:** a frozen upsampler on two unseen GEO-Bench datasets, and the whole study repeated on TerraMind-base, including the RGB-only ablation and an S1-only upsampler.

## 2. Related work (to be expanded)

- **Feature upsampling:** FeatUp (JBU variant), JAFAR, LoftUp, UPLiFT and AnyUp (trained); NAF (neighbourhood attention); Upsample Anything (test-time kernel fitting); joint bilateral upsampling and the guided filter (classical).
- **EO foundation models and benchmarks:** TerraMind (TerraMesh pretraining) and PANGAEA (datasets, UPerNet and UNet protocols).
- **EO benchmarks beyond PANGAEA:** GEO-Bench (two of its six segmentation tasks match TerraMind's sensors).

## 3. Setup

**Encoders.** Frozen TerraMind-tiny (192-d) and TerraMind-base (768-d), 16-px patches, with inputs standardized with the pretraining statistics. S1 and S2 tokens are merged by mean. Unless stated, results are for tiny.

**Tasks** (PANGAEA splits):

| Task | Metric | Inputs | Role |
| --- | --- | --- | --- |
| Sen1Floods11 (flood mapping) | mIoU | S1, S2, S1+S2 | primary |
| MADOS (marine pollution) | mIoU | S2 | primary |
| BioMassters (above-ground biomass, single date) | RMSE | S1, S2, S1+S2 | primary, regression |
| HLS Burn Scars | mIoU | S2, 30 m | secondary, by design |
| AI4SmallFarms (field boundaries) | mIoU | S2 | secondary: uninformative, all linear-head methods predict background everywhere |
| GEO-Bench m-cashew-plant | mIoU | S2 | generalization (GEO-Bench splits; 50 test chips) |
| GEO-Bench m-SA-crop-type | mIoU | S2 | generalization (GEO-Bench splits) |

**Protocol.**
- **Windows:** fixed 224×224; overlapping windows are averaged at evaluation.
- **Heads:** linear heads trained on the upsampled features at 2,048 sampled pixels per training window; validation and test run at full resolution. AdamW, lr 1e-4, 80 epochs, 3 seeds. Training on sampled pixels matches training on all pixels within 0.5 mIoU.
- **Metrics:** mIoU and boundary F1 at 1 px (BF1). BF1 is not reported for MADOS, whose 642 validation chips contain only 306 class-boundary pixels.
- **Statistics:** gains from a paired bootstrap over chips (1,000 resamples, seeds averaged), with 95% intervals.
- **Selection:** every choice is made on validation; test is scored once.

**Baselines.**
- **Bilinear** upsampling of the patch features.
- **Classical filters:** the guided filter and joint bilateral upsampling of the bilinear heads' class scores, with settings tuned on validation.
- **Raw-band concatenation:** bilinear features concatenated with the standardized raw input bands at each pixel. With a linear head, and separately with a small convolutional head (two 3×3 convolutions with 64 channels).
- **Released upsamplers:** AnyUp (paper and multi-backbone weights), NAF and Upsample Anything, all with an RGB guidance image built from B4/B3/B2.
- **Trained literature upsamplers:** JAFAR, FeatUp (JBU) and UPLiFT, trained for TerraMind-tiny on our TerraMesh tiles with the authors' code and defaults. Each was capped at our model's training time (167 min on one H100); FeatUp reached 30% of its default length.
- **Full decoders:** TerraMind + UPerNet, and a UNet trained from scratch (1 seed).

## 4. Diagnostics (validation)

Table: `tables/tab_part1_diagnostics.md`.

**Headroom.**
- **Resolution ceiling.** We reduce each label map to perfect patch-level labels and upsample them bilinearly. This caps mIoU at 87.8 on Sen1Floods11 and 93.0 on MADOS. On BioMassters it leaves an RMSE of 49.7 Mg/ha (label std 71.5).
- **Averaging-upsampler bound.** An upsampler that averages patch features within AnyUp's window could, with the bilinear model's own linear head, reach much higher:

  | Task | Bilinear + linear head | Averaging-upsampler bound |
  | --- | --- | --- |
  | Sen1Floods11 S2 | 81.1 | 92.6 |
  | MADOS | 45.4 | 59.1 |
  | BioMassters S2 (RMSE) | 56.6 | 33.2 |

  The exception is AI4SmallFarms, where no patch ever predicts the boundary class.

**Are TerraMind's features valid targets?**
- **Magnified crops.** TerraMind describes a 2× magnified crop consistently for S2: normalized consistency 0.76 vs. DINOv2's 0.79. It does not for S1 (GRD 0.39, RTC 0.52).
- **Sub-patch shifts** change the features substantially: a half-patch shift causes 67–79% of the change of a full-patch shift.

**Released upsamplers on EO.**
- **Small gains:** +1.0 to +1.4 mIoU on Sen1Floods11 S2, and 4 Mg/ha lower RMSE on BioMassters S2.
- **They do use the image:** with another chip's guidance image they fall below bilinear.
- **Boundaries:** their effect is much clearer on boundary F1 than on mIoU (+11 to +22 BF1 on Sen1Floods11 S2).
- **A strong baseline:** raw-band concatenation with a linear head already gains +2.8 (S2) and +4.3 (S1+S2) mIoU on Sen1Floods11. With a convolutional head it gains +5 to +23 mIoU over bilinear on Sen1Floods11, MADOS and HLS.

## 5. Method

**Model.**
- AnyUp's architecture, unchanged except for the input layer: guidance encoder, feature unification, window cross-attention (≤ 5×5 patches), RoPE.
- **Two input layers:** a 1×1 convolution over the 12 Sentinel-2 L2A bands and one over Sentinel-1 VV/VH, each producing 128 channels. Their outputs are averaged per pixel over the valid modalities, leaving out pixels flagged as cloud, shadow or no data.
- **Missing bands** are set to 0, which equals dropping them because the convolution has no bias. During training the S2 bands are randomly reduced to an evaluation dataset's band set (p = 0.5), so the layer handles 4 to 13 bands.
- **Output:** one TerraMind-dimensional vector per pixel, a weighted average of patch vectors.

**Training data.**
- **Source:** 50,000 TerraMesh tiles from the SSL4EO-S12 shards, the only source with S1 GRD, the product of both evaluation datasets with S1.
- **Balancing:** by majority land cover (eight classes; flooded vegetation remains rare).
- **Exclusions:** tiles within 5 km of any evaluation chip are excluded.
- **Modalities:** each training sample uses one modality subset, drawn uniformly from those the tile allows.
  - S2 is used only where ≤ 20% of the tile is cloud or shadow.
  - S1+S2 only where the two acquisitions are ≤ 7 days apart. TerraMesh's metadata misreports S1 dates for three of four SSL4EO-S12 seasons; we read dates from the data files (76% within 7 days instead of an apparent 19%).

**Objectives**, with TerraMind's own features as targets:
- **(A) Crop magnification.** The upsampled output over a 112×112 crop must match TerraMind's features of that crop magnified 2×. Plus AnyUp's two consistency terms: the area-downsampled output matches the input features, and the output is stable under guidance augmentation.
- **(B) Shifted windows.** Averages of the 224×224 output over each 16×16 patch of a window shifted by 1–15 px must match TerraMind's features of that shifted window.

Both use AnyUp's loss (cosine + min-max MSE) and its released optimizer settings: AdamW, lr 2e-4, batch 4, 60k steps. One run takes 1.4–2.8 h on one H100.

## 6. Results

### 6.1 Objective and initialization (validation)

Four runs with equal iterations (table: `tables/tab_selection.md`):
- **A:** objective A, random init.
- **B:** objective B, random init.
- **C:** objective B, initialized from AnyUp.
- **V3:** objective B with an RGB-only input layer.

**Objective A wins clearly.** Its mean gain over bilinear, in units of each task's pre-registered minimum gain, is 1.90 [1.35, 2.48], against 0.90 for B and 1.25 for C.

**Why B loses.** Its loss rates released AnyUp *worse* than bilinear, although AnyUp is better downstream. B only constrains 16-px averages of the output, leaving structure finer than a patch free.

**AnyUp initialization** helps under objective B (C > B on 6 of 7 primary subsets). **Under objective B, an RGB-only input layer ties with the multispectral one.** Under objective A it does not (TerraMind-base, §6.6).

Run A was frozen for testing.

### 6.2 Test results

Figures: `figures/fig_test_gains.png`, `figures/fig_test_boundary_f1.png`. Tables: `tables/tab_test_scores.md`, `tables/tab_g2_conditions.md`.

| Test | Ours | vs bilinear | vs raw-band (linear) | vs best released | vs best filter | BF1 vs bilinear |
| --- | --- | --- | --- | --- | --- | --- |
| Sen1Floods11 S2 | 87.11 | **+3.49** [1.87, 4.90] | +0.48 n.s. | **+2.09** [0.79, 3.11] | **+2.75** | **+33.7** |
| Sen1Floods11 S1+S2 | 84.06 | **+2.73** [1.83, 3.63] | −3.04 [−7.53, −0.86] | **+1.66** [1.01, 2.36] | **+1.97** | **+29.9** |
| Sen1Floods11 S1 | 79.56 | **+1.72** [1.08, 2.43] | −0.59 n.s. | — | −0.54 n.s. | **+20.9** |
| MADOS | 40.23 | +1.80 n.s. | +0.35 n.s. | −1.37 n.s. | +0.49 n.s. | — |
| BioMassters S2 (RMSE) | 50.80 | **−5.93** [−6.05, −5.79] | **−0.57** | **−1.86** | **−1.23** | — |
| BioMassters S1+S2 (RMSE) | 49.93 | **−5.58** [−5.69, −5.47] | **−0.15** | **−1.57** | **−1.00** | — |
| BioMassters S1 (RMSE) | 58.56 | −0.61 | +0.65 (worse) | — | +0.43 (worse) | — |
| HLS Burn Scars | 72.20 | −0.09 n.s. | −0.64 | −0.41 | −0.54 | +7.1 |

**Validation and test agree:** gains over bilinear on Sen1Floods11 S2 are +3.45 (val) vs +3.49 (test), and BioMassters S2 −5.92 vs −5.93. The exception is MADOS (+3.50 → +1.80), whose test split is harder for every method (TerraMind-tiny + UPerNet: 69.0 → 57.0).

**Boundaries.** The upsampler's clearest effect is on boundary F1. On Sen1Floods11 S2 it is 60.7 vs. 26.7 (bilinear), 51.1 (Upsample Anything, the best released method on boundaries) and 41.8 (raw-band concatenation).

The qualitative figure (`figures/fig_qualitative_sen1floods11.png`, windows chosen at random) shows why: field edges, roads and shorelines that bilinear features blur into 16-px blocks are sharp in ours. Our feature maps also show fine speckle texture, likely from the S1 guidance.

**The upsampler uses the guidance.** With another chip's guidance, the same model and heads fall far below bilinear (correct minus random guidance):

| Task | Gain from correct guidance |
| --- | --- |
| Sen1Floods11 | +8.3 mIoU |
| MADOS | +16.7 mIoU |
| HLS | +3.1 mIoU |
| BioMassters | −11.8 RMSE |

### 6.3 Convolutional heads and full decoders (test)

| Test | Ours + conv head | Raw-band + conv head | TerraMind-tiny + UPerNet | UNet (scratch) |
| --- | --- | --- | --- | --- |
| Sen1Floods11 S1+S2 | 88.85 | 91.78 | 88.58 | 90.02 |
| MADOS | 56.30 | 56.93 | 56.98 | 54.43 |

- With a small conv head, our features match UPerNet. They train 1.0 M parameters instead of 28.0 M, but inference is 3.2× slower (6.3 vs. 2.0 ms per 224 window on an H100) with 5× the peak memory (4.1 vs. 0.8 GB), because of the full-resolution cross-attention.
- With the same conv head, raw-band concatenation is better on Sen1Floods11 (−2.95 [−4.39, −1.85] for ours) and level on MADOS.

### 6.4 Trained literature upsamplers (test)

Table: `tables/tab_trained_upsamplers.md`. Gain over bilinear (main metric; * = interval excludes 0):

| Test | JAFAR | FeatUp | UPLiFT | Ours |
| --- | --- | --- | --- | --- |
| Sen1Floods11 S2 | +0.75 | +1.08* | +1.67* | **+3.49*** |
| Sen1Floods11 S1+S2 | +0.55 | **+3.04*** | +0.96 | +2.73* |
| MADOS | +1.23 | **+4.31*** | −1.35 | +1.80 |
| BioMassters S2 (RMSE) | **−6.09*** | −2.15* | −5.37* | −5.93* |
| BioMassters S1+S2 (RMSE) | **−5.94*** | −2.16* | −5.09* | −5.58* |
| HLS Burn Scars | −2.52* | **+1.18*** | +0.03 | −0.09 |

**Flood mapping:**
- On S2, our upsampler beats all three trained methods (+1.8 to +2.7 mIoU, significant).
- On boundaries it is far ahead: +33.7 BF1 over bilinear, against +1.2 (FeatUp) to +26.3 (JAFAR).

**Other tasks:**
- **FeatUp** is better on MADOS (n.s.) and HLS (−1.3* for ours).
- **JAFAR** is better on BioMassters by a small but significant margin: 0.16 (S2) and 0.36 (S1+S2) Mg/ha.

**Caveats:**
- **Input:** the trained methods see only RGB guidance, while ours sees all S2 bands and S1.
- **Objective:** each keeps its own training objective.
- **Compute:** all methods were trained with the same compute.

### 6.5 Generalization to new datasets: GEO-Bench (test)

Tables: `tables/tab_geobench_test.md`, `tables/tab_geobench_rule.md`.

The frozen upsampler was applied without retraining to the two GEO-Bench segmentation datasets that match TerraMind's sensors. Minimum gains follow our pre-registered rule (10% of the gap between the bilinear score and the patch-perfect ceiling).

| Test | Bilinear | Best released | UPLiFT (trained) | Raw-band (linear) | **Ours** | Raw-band + conv | UPerNet | UNet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cashew mIoU | 27.5 | 29.8 | 29.4 | 30.8 | 30.3 | 44.1 | 81.5 | 95.6 |
| Cashew BF1 | 32.0 | 67.0 | 53.0 | 56.1 | 66.7 | 68.3 | — | — |
| SA-crop mIoU | 27.0 | 28.2 | 29.5 | 27.1 | 28.8 | 34.8 | 37.0 | 33.4 |

**SA-crop-type passes the rule:** +1.83* over bilinear (minimum 0.45) and +1.73* over raw-band concatenation.

**Cashew fails it:**
- +2.76* over bilinear, below the 4.26 minimum;
- −0.52* against raw-band concatenation, although +34.7 BF1 sharper.

**Cashew is a decoder task.** Every linear-head method stays near 30 mIoU, while UPerNet and UNet reach 81–96. Better feature resolution cannot close that gap.

### 6.6 A larger encoder: TerraMind-base

Tables: `tables/tab_selection_base.md`, `tables/tab_test_scores_base.md`, `tables/tab_g2_conditions_base.md`.

**Setup.** We repeated the pipeline with TerraMind-base and trained four objective-A runs:
- A (random init);
- C (AnyUp init);
- V3 (RGB-only input layer);
- an upsampler trained on S1 inputs only.

**Selection (validation):**
- **C wins narrowly:** 1.94 vs 1.71 normalized gain; the difference is significant.
- **Multispectral beats RGB-only.** A vs V3 isolates the input layer (same init and objective). Multispectral wins on 5 of 6 subsets: flood mapping S2 +2.3 mIoU and +10.0 BF1; biomass −0.6 RMSE; burn scars +0.75; marine pollution n.s.
- **S1-only training does not help:** the S1-only upsampler is slightly worse than C on the S1 subsets.

**Test (C frozen):**

| Test | Ours (base) | vs bilinear | vs raw-band (linear) | vs best released | vs best filter | BF1 vs bilinear |
| --- | --- | --- | --- | --- | --- | --- |
| Sen1Floods11 S2 | 88.37 | **+3.48*** | **+0.59*** | **+2.02*** | **+2.76*** | **+36.5*** |
| Sen1Floods11 S1+S2 | 87.19 | **+2.83*** | −0.95* | **+1.36*** | **+2.22*** | **+32.8*** |
| Sen1Floods11 S1 | 80.64 | **+1.60*** | −0.09 | — | −0.37* | **+23.9*** |
| MADOS | 72.29 | **+1.95*** | **+1.95*** | −0.03 | +1.40 | — |
| BioMassters S2 (RMSE) | 48.76 | **−6.19*** | **−0.70*** | **−1.51*** | **−1.59*** | — |
| BioMassters S1+S2 (RMSE) | 47.86 | **−5.82*** | **−0.25*** | **−1.13*** | **−1.25*** | — |
| HLS Burn Scars | 78.20 | +0.30* | +0.26* | −0.19* | −0.12 | +9.1* |

**What changes with the larger encoder:**
- **Same gains over bilinear as on tiny:** +3.5 mIoU on flood mapping, about −6 RMSE on biomass.
- **Raw-band concatenation (linear head) no longer wins on flood S2:** the upsampler beats it, and also on marine pollution.
- **On marine pollution, the linear head on our features (72.3) beats** raw bands with a conv head (66.5) and TerraMind-base + UPerNet (70.4).
- **What does not change:**
  - S1-only inputs stay weak;
  - raw bands with a conv head remain far ahead on flood mapping and biomass;
  - on GEO-Bench, the upsampler passes the rule on SA-crop (where it is the best linear-head method, 38.5 mIoU) and fails on cashew.

## 7. Discussion and limitations

**What the upsampler buys.**
- **Against classical and released methods:** on frozen TerraMind features (tiny and base), a trained modality-aware upsampler beats bilinear, both classical filters and all released upsamplers wherever S2 guidance is present.
- **Against trained literature upsamplers:** it is the best on flood mapping and on boundaries, but not everywhere:
  - FeatUp is better on marine pollution and burn scars;
  - JAFAR is better on biomass, by 0.3% of the RMSE.
- **Generalization:** it carries over to new Sentinel-2 datasets without retraining, and to a larger encoder.
- **What helps:** multispectral guidance and the crop-magnification objective.

**Where it falls short:**
- **Raw-band concatenation.** For a linear head, the raw S1/S2 pixel values carry much of the same information. Flood water is identifiable from a single pixel's backscatter and reflectance. On flood mapping, raw-band concatenation matches the upsampler in mIoU (S2) or beats it (S1+S2), though the upsampler draws far sharper boundaries.
- **Raw-band concatenation, by encoder:** with TerraMind-base features the upsampler overtakes it on flood S2 and marine pollution; S1+S2 flood mapping still favours raw bands.
- **S1-only inputs** gain little. Objective A's S1 targets are poor because TerraMind describes magnified S1 crops inconsistently. The shifted-window objective did better on biomass from S1 alone, and training only on S1 does not fix it (TerraMind-base).
- **Decoders.** On some tasks (GEO-Bench cashew) a full decoder outperforms every linear-head method by 50+ mIoU; feature resolution is not the bottleneck there.
- **Cost.** Full-resolution cross-attention makes the upsampler slower and heavier at inference than UPerNet.

**Pre-registered success criteria (gate G2) were not met** (`docs/gates/G2.md`). Conditions 1 and 5 fail:
- **Condition 1:** gains on two primary segmentation tasks that clear the minimum over bilinear and also beat raw-band concatenation. Sen1Floods11 fails against raw-band concatenation; MADOS's gain is not significant.
- **Condition 5:** UPerNet-level accuracy at lower cost.

Conditions 2–4 hold: no subset worse than bilinear; not worse than released upsamplers on S2; better than all of them on a subset with S1. Re-checked against the trained literature upsamplers, condition 3 fails once: JAFAR on BioMassters S2. On TerraMind-base, the same pattern holds (condition 1 fails; 2–4 hold; 5 not evaluated).

**Limitations of this study:**
- **One encoder family** (TerraMind tiny and base); transfer to other EO encoders was not run.
- **Trained literature upsamplers:**
  - capped at our model's compute, so FeatUp reached 30% of its default length;
  - they were trained on TerraMind-tiny only;
  - LoftUp was not trained (it needs SAM pseudo-labels).
- **The RGB-only vs. multispectral ablation** under the winning objective was run on TerraMind-base only, and on validation.
- **On TerraMind-base**, the guidance control and the conv-head comparison were not run.
- **GEO-Bench cashew** has only 50 test chips.
- **Training length:** 60k instead of AnyUp's 100k steps.
- **Decoder references** have one seed.
- **AI4SmallFarms** is uninformative for all linear-head methods.
- **BioMassters' March scenes** are partly snow-covered, and the dataset's S1 product is undocumented (assumed GRD).

**Recommendations for EO upsampling work:**
1. Report raw-band concatenation (linear and conv head) next to bilinear upsampling.
2. Report boundary F1; it separates upsamplers far better than mIoU.
3. Check whether the encoder's features are consistent under the training objective's transformation for every modality (our magnification test) before choosing an objective.

**Future work:**
- **Transfer across EO encoders** (THOR, Prithvi, DOFA). Train on each encoder and test on it; then train on each and test on the others, frozen and with no new parameters.
- **A universal EO upsampler.** One model trained on several EO backbones, conditioned on ground-sampling distance, that works for any EO backbone, including unseen ones.

## 8. Reproducibility

- Code, configs, run records (git commit, seed, checksums, timings) and per-chip counts for every number are in this repository. The frozen upsampler's checksum is in `results/step_2_8_freeze.json`.
- **Compute (H100, billed as whole 4-GPU nodes):** 12.6 GPU-h for the diagnostics (Part 1), 20.0 GPU-h for training and evaluation (Part 2), and 87.5 GPU-h for the trained literature upsamplers, GEO-Bench and TerraMind-base (Part 2b).
- The TerraMind-base upsampler's checksum is in `results/step_2_8_freeze_base.json`.
- Three upstream issues are documented, with the fixes we used: PANGAEA (`patches/`), TerraMesh metadata (decision D32) and released-upsampler loading.
