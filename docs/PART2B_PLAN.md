# Part 2b plan: more datasets, TerraMind-base, trained literature upsamplers (approved by the PI 2026-11-29, D40)

## Context

Parts 1–2 are finished and written up (`docs/report/technical_report.md`, `docs/paper/draft.md`).

**What the reviewers' gaps are:**
- **Only one encoder** was tested: TerraMind-tiny.
- **Only two informative primary segmentation tasks:** AI4SmallFarms is uninformative, and HLS is at 30 m.
- **No trained literature upsamplers.** FeatUp, JAFAR and UPLiFT were dropped in D31.
- **One ablation is missing:** RGB-only vs multispectral input, under the winning objective A.

The PI asks for:
1. more segmentation datasets, from GEO-Bench;
2. the experiments redone on TerraMind-base;
3. trained literature upsamplers;
4. future work: transfer to THOR, Prithvi and DOFA, and a universal EO upsampler.

### Estimation basis

All GPU-h are **billed** (whole 4-GPU nodes, as on dc-hwai). They are extrapolated from measured jobs:

| Measured job | Contents | Billed GPU-h |
| --- | --- | --- |
| J2 | Caching + released upsamplers + all heads, 5 tasks | 9.05 |
| J5 | 4 training runs of 60k steps + validation heads | 11.9 |
| J7 | Full test evaluation, 5 tasks | 6.85 |

Per-run speeds on H100, with four runs sharing a node:
- objective A: 6 it/s, so 60k steps take 2.8 h;
- Upsample Anything fit: 1.9 s per window.

Account: about 4,500 core-h, roughly 280 GPU-h, shared with the group.

## Work package A: trained literature upsamplers on TerraMind-tiny (plan step 2.7). Do first.

This is the cheapest package and closes the most visible gap. It reuses the whole existing pipeline.

1. **Integration.** Clone JAFAR, FeatUp (JBU variant) and UPLiFT into `third_party/` and pin them in `docs/third_party.md`. LoftUp is optional.
   - Each trains with **its own code and default settings**.
   - TerraMind-tiny is the backbone: S2 or S1+S2 input per tile, chosen at random. Guidance is the step 1.9 RGB image, so these methods are evaluated only on subsets with S2.
   - Training data: the step 2.1 tiles, reading the existing shards in `data/terramesh_train/` via `eoup.data.terramesh_train.TerraMeshTiles`.
   - Backbone wrapper: `eoup.encoders.terramind.TerraMindEncoder`.
   - New code: thin wrappers in `src/eoup/baselines/trained/{jafar,featup,uplift}.py`. Each exposes `forward(rgb_norm, feats)`, like `AnyUpUpsampler` in `src/eoup/upsamplers/released.py`.
   - Patches to upstream code, if unavoidable, go in `patches/`.
2. **Compute cap = our run A's training compute** (2.8 GPU-hours on one H100), as the plan requires.
3. **Evaluation:**
   - Add the methods to `FeatureSource` (`src/eoup/eval/part1.py`), `scripts/cache_upsampled.py` and `scripts/train_heads.py`.
   - Validation heads first. Then test, with saved heads via `scripts/evaluate_test.py` (the D38 protocol).
   - Adding methods to the test table is pre-specified by plan step 2.7, so nothing is selected on test.
4. **Outputs:**
   - new rows in the G2 tables;
   - G2 condition 3 checked against the full set of methods;
   - updated report and paper.

| Job | Contents | GPU-h |
| --- | --- | --- |
| Smoke | Each method, 200 steps, plus throughput | 1 |
| Training | 3–4 methods in parallel on one node, ≤ 3 h | 12 |
| Validation + test | Caching at sampled pixels, heads, test scoring, 5 tasks | 4 |
| **Total A** | | **≈ 17** |

## Work package B: more segmentation datasets (GEO-Bench)

GEO-Bench has six segmentation tasks. Only two match TerraMind's sensors (Sentinel-2 at 10 m); the others are high-resolution aerial RGB or NAIP imagery.

- **Add (recommended):**
  - **m-cashew-plantation:** Benin, Sentinel-2, 13 bands, 256²;
  - **m-SA-crop-type:** South Africa, Sentinel-2, 13 bands, 256².

  Both are in-domain for the S2 input layer. Agricultural parcels at 10 m give a field-boundary task with plausible patch-level headroom.
- **Optional, off-domain stress test:** **m-chesapeake-landcover** (NAIP RGB+NIR at 1 m). It is fed as S2 RGB+NIR and reported separately, like HLS.
- **Excluded:** m-pv4ger-seg, m-nz-cattle and m-NeonTree. They are sub-metre RGB, outside TerraMind's modalities, and their GSD is unsupported. This is stated as a limitation.

Steps for each new dataset:
1. **Data.**
   - Download GEO-Bench on the login node into `data/geobench/`. Keep its HDF5 files and do not extract loose tiles (inode rule).
   - Use GEO-Bench's own train/val/test splits.
   - Write a `TaskSpec` in `src/eoup/data/tasks.py` and a loader. A `TaskData`-compatible reader is needed because PANGAEA has no GEO-Bench loader.
   - Record band mapping and units in `docs/data.md`.
2. **Diagnostics on validation**, reusing the existing scripts:
   - `step_1_7` headroom; this decides whether a dataset counts as primary, using the G0 3-point rule;
   - `cache_inputs.py`, `cache_upsampled.py`, `train_heads.py` (steps 1.4, 1.8, 1.10–1.13, filters, raw bands);
   - our frozen run A, with no retraining (a generalization test);
   - UPerNet + UNet references, through a GEO-Bench config in `configs/pangaea/`.
3. **Pre-registration.** Minimum gains are fixed at 10% of the step 1.7 distance, as in G0. Then test is scored once.

| Item (per S2 dataset) | GPU-h |
| --- | --- |
| Caching + released upsamplers (incl. Upsample Anything fits) | 1.5 |
| Validation heads + filters | 1 |
| Test scoring | 0.5 |
| UPerNet + UNet references (1 seed) | 1 |
| **Total per dataset** | **≈ 4** |

| Option | GPU-h |
| --- | --- |
| Two S2 datasets (recommended) | ≈ 8 |
| Plus chesapeake | ≈ 12 |

If package A runs first, its trained upsamplers are evaluated on the new datasets too (+1).

## Work package C: TerraMind-base (768-d features)

1. **Part 1 on base, validation:** feature caches, released upsamplers, all baselines, steps 1.5/1.6/1.7/1.8.
   - Upsample Anything kernels depend only on the image, so the existing fits are **reused**.
   - Released upsamplers and heads cost about 3–4× more with 768-d values.
   - TerraMind-B + UPerNet validation references already exist (step 1.1); only BioMassters needs training.
2. **Training: one node, four runs of objective A in parallel, 60k steps:**
   - A-base, random init;
   - C-A-base: AnyUp initialization;
   - **V3-A-base: RGB-only input.** This answers the missing step 2.6 ablation under the winning objective;
   - A-base trained on S1 only. This is the G1 fallback, and tests whether S1-only training fixes the S1 weakness.

   Speed, extrapolated: the base encoder runs twice per step, which makes each step about 2.5–3× slower than tiny. That means about 7–8 h per run.

   **Lean option:** 40k steps, about 5 h.
3. **Selection** on validation with the step 2.5/2.6 rules (`scripts/g1_summary.py`, parameterized by encoder). Then a gate report, freeze, and test (`scripts/evaluate_test.py`, `scripts/g2_summary.py`).
4. **Code changes:**
   - an `--encoder {tiny,base}` option through `cache_inputs.py`, `train_upsampler.py`, the configs and the run ids;
   - cache directories keyed by encoder (`cache/part1/<encoder>/…`);
   - `EOUpsampler` already accepts any feature dimension.

| Job | GPU-h (full) | GPU-h (lean) |
| --- | --- | --- |
| Smoke + throughput | 1 | 1 |
| Part 1 diagnostics + baselines (validation) | 16 | 12 |
| Training: 4 runs | 32 (8 h node) | 22 (40k steps) |
| Validation heads for 4 runs | 4 | 4 |
| Test scoring + decoder references | 12 | 10 |
| **Total C** | **≈ 65** | **≈ 49** |

Doing package A on base as well would add about 25 GPU-h; recommended only if package A pays off on tiny.

## Summary of estimates

| Package | GPU-h | Core-h |
| --- | --- | --- |
| A: trained literature upsamplers (tiny) | ≈ 17 | ≈ 270 |
| B: GEO-Bench, 2 S2 datasets (+ chesapeake) | ≈ 8 (12) | ≈ 130 (190) |
| C: TerraMind-base, full (lean) | ≈ 65 (49) | ≈ 1,040 (780) |
| Reserve, ~15% (reruns, failures) | ≈ 13 | ≈ 210 |
| **Total** | **≈ 103 (lean ≈ 87)** | **≈ 1,650 (1,400)** |

That is 31–37% of the account's remaining ~4,500 core-h, which is shared. **A PI cap per package is needed.**

**Order:** A → B → C.
- A and B reuse the tiny pipeline and frozen run A, and are cheap.
- C is the big one, and gains from A's and B's code being in place.

**Gates:**
- After A + B: one gate report (validation, then test).
- C gets its own validation gate (G1-base) before its test.

## Future work (written into the report and paper; not budgeted here)

1. **Transfer to THOR, Prithvi and DOFA.**
   - **Within-encoder:** train our upsampler for each encoder and test on that encoder. This is a 3×3 matrix's diagonal.
   - **Cross-encoder:** apply each trained upsampler, frozen and unchanged, to the other encoders (off-diagonal).
   - AnyUp's feature-unification layer accepts any feature dimension, so no new parameters are needed.
   - Rough cost: about 8–15 GPU-h of training per encoder (one node, packed), plus about 10 GPU-h of evaluation per encoder across the matrix. **Order of magnitude: 60–80 GPU-h.**
2. **A universal EO upsampler for any EO backbone.**
   - One model trained on several encoders at once (AnyUp's multi-backbone recipe): one encoder per batch, loss averaged per feature element, per-encoder norm logging.
   - Ground-sampling-distance and upsampling-factor conditioning via FiLM (plan step 3.7).
   - An image-only-keys variant as the encoder-agnostic control (plan step 3.4).
   - Evaluated on held-out encoders with no new parameters.
   - **Order of magnitude: 40–60 GPU-h** of training plus evaluation, on top of item 1.

## Files to create or modify

- **New:** `src/eoup/baselines/trained/`, `src/eoup/data/geobench.py`, `configs/part2b/*.yaml`, `jobs/j9…`, `docs/PART2B_PLAN.md` (this plan, approved), `patches/<repo>_*.patch` if needed.
- **Modified:**
  - `src/eoup/data/tasks.py`: GEO-Bench task specs;
  - `src/eoup/eval/part1.py`: `FeatureSource` with trained baselines, encoder option;
  - `scripts/cache_inputs.py`, `scripts/cache_upsampled.py`, `scripts/train_heads.py`, `scripts/evaluate_test.py`, `scripts/g1_summary.py`, `scripts/g2_summary.py`: encoder and dataset parameters;
  - `scripts/train_upsampler.py`: encoder option;
  - `docs/report/technical_report.md`, `docs/paper/draft.md`: future-work section now, results later.

## Verification

- **Unit tests:**
  - each trained-baseline wrapper: output shape;
  - GEO-Bench loader: bands, units, label values;
  - encoder option: 768-d features end to end, on CPU, at small size.
- **Smoke job before every long job:** production settings, few steps.
- **Reproduction checks:**
  - the step 1.1 check repeated on base (already passed);
  - the test script's validation dry run reproduces the validation scores before any test scoring (D38).
- **Spend:** `scripts/compute_spend.py --since <start> --cap <PI cap>` after every job.
