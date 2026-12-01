# Part 2d plan: four GEO-Bench-2 segmentation datasets on TerraMind-base (approved by the PI 2026-12-01, D52: scenario A, cap 45 GPU-h)

## Goal

Extend the TerraMind-base boundary report (D51: base only, boundary F1 leads, linear heads are the main result, UPerNet is
a reference) with four widely used Sentinel segmentation datasets, chosen by the PI on 2026-12-01:

| Dataset | Task | Why it is in |
| --- | --- | --- |
| **Fields of The World (FTW)** | field boundaries, 3 classes (background, field, field boundary) | the most direct boundary task; replaces AI4SmallFarms, which is uninformative with linear heads |
| **PASTIS** | crop-type parcels in France, 19 classes | dense parcel edges; tests our known weakness (false edges on SA-crop) |
| **Kuro Siwo** | flood mapping from Sentinel-1 radar | a second, larger flood dataset, radar only; checks whether the flood result generalizes |
| **CloudSEN12** | clouds and cloud shadows, 4 classes | very widely used; sharp shadow edges |

All four are taken from **GEO-Bench-2** (2025), with its own train/validation/test splits. GEO-Bench-2 also contains HLS
Burn Scars and BioMassters, which we already report, so the paper can say it covers GEO-Bench-2's Sentinel
segmentation datasets.

**A confirmatory test.** Boundary F1 became the lead metric after the first test results (stated in the report). On these
four datasets, the comparisons and the primary metric are fixed **before any number is seen** (section 4). This turns
them into a pre-registered test of the boundary claim, which partly answers the "post-test framing" caveat.

## 1. The data (checked on 2026-12-01 from the GEO-Bench-2 files)

GEO-Bench-2 ships each dataset as one or a few large container files ("tortilla" format: GeoTIFF or HDF5 samples plus a
parquet index). This fits our storage rule: few files, read in place, never extracted.

| Dataset | Files, size | Train / val / test chips | Chip size | What a sample holds | Licence |
| --- | --- | --- | --- | --- | --- |
| FTW | 1 file, 4.0 GB | 4,000 / 1,000 / 2,000 | 256 px | 2 S2 dates ("windows" A and B), each RGB + NIR (uint16, reflectance × 1e4); 3-class mask; instance mask | CC-BY-4.0 (14 countries with open labels) |
| Kuro Siwo | 1 file, 7.5 GB | 4,000 / 1,000 / 2,000 | 224 px | S1 VV, VH at 2 pre-flood dates and 1 post-flood date (linear power); DEM; mask; invalid-data mask | CC-BY |
| CloudSEN12 | 1 file, 9.9 GB | 4,000 / 535 / 975 | 512 px | S2 L2A, 14 bands (12 spectral + 2 to identify, probably AOT and WVP); 4-class mask | CC0 |
| PASTIS | 3 files, 53 GB | 1,455 / 482 / 496 | 128 px | S2 time series (~38 dates, 10 bands), S1 ascending and descending series; semantic and instance labels | Etalab 2.0 |

Total download is about 75 GB, onto the login node, into `data/geobench2/`. project1 has 14 TB free, and it adds about 10 files.

## 2. Protocol choices

These follow the existing protocol (frozen encoder, single date, 224-px windows, D3).

| Item | Choice | Reason |
| --- | --- | --- |
| Inputs | FTW, CloudSEN12, PASTIS: **S2 only**. Kuro Siwo: **S1 only** (VV, VH; linear power converted to dB; S1GRD modality). | Our upsampler takes S1/S2 only. PASTIS S1+S2 would add a subset for little gain; Kuro Siwo's DEM is not an input of ours. |
| One date per chip | **FTW:** the window (A or B) with the lower median blue reflectance (a cloud and snow proxy). **PASTIS:** among the June–August dates, the one with the lowest median blue reflectance. **Kuro Siwo:** the post-flood image. Both rules use the image only, never the labels. | Our protocol is single-date. In the first FTW sample checked, window B is cloud-covered (all bands ≈ 6,500). PANGAEA's single-date PASTIS rule takes the last date (October, after harvest), where parcels are barely visible. |
| Labels | **FTW:** 3 classes as given; IoU of the "field boundary" class reported as the main class. **PASTIS:** background + 18 crops (19 classes), void label ignored. **CloudSEN12:** 4 classes as given. **Kuro Siwo:** the benchmark's 3 classes (no water, permanent water, flood; PI, D52), "no data" ignored. | Benchmark label sets wherever they are well posed for a single image. |
| Training windows | **One window per training chip** (seeded random choice among the D3 windows), so at most 4,000 per dataset. Same windows for every method. | Matters only for CloudSEN12 (512 px chips: 16,000 windows under D3). Linear heads do not need more, and SA-crop used 3,000. |
| Val / test | Full GEO-Bench-2 splits; D3 sliding windows (256 px → 4 windows, 512 px → 9). | Every pixel scored; official splits. |
| PASTIS 128 px chips | Padded to 224 with zeros, labels padded with "ignore" (existing D3 rule; PANGAEA pads the same way). The content covers 8 × 8 of the 14 × 14 patches. | No resizing (it would change the GSD). |
| Conv heads | The raw-bands + conv head is **saved after validation and reused on test**, not retrained. | D38 retrained conv heads only because they were never saved. Saving matches D38's rule ("the head saved by its validation run") and saves ≈ 5 GPU-h. |

**Methods (as in Part 2c):**
- No upsampling (nearest), bilinear, guided filter, JBU, AnyUp (paper and multi), NAF, Upsample Anything;
- JAFAR, FeatUp, UPLiFT (trained for base in Part 2c; checkpoints exist);
- raw bands with a linear head and with a conv head;
- ours (frozen C_base), and the guidance control (ours fed another chip's image);
- the perfect-patch-label ceiling (labels only).

Methods that need an RGB image (Upsample Anything, JAFAR, FeatUp, UPLiFT, the guidance control) cannot run on Kuro Siwo
(radar only), as on Sen1Floods11 S1. Linear heads use 3 seeds. Every method gets the same heads and windows.

**UPerNet references:** TerraMind-base + UPerNet, plain and with our features (step 2.12(b) fusion), scored with our
scorer. The number of seeds and whether to include the raw-bands arm is PI decision 2.

## 3. Engineering work (no GPU)

1. **Reader** `src/eoup/data/geobench2.py`. It parses the tortilla header and parquet index with pandas, and reads samples
   by byte range with tifffile or h5py, so no new dependency is needed. It contains the per-dataset adapters (date rule,
   units, label maps), runs on the login node, and has tests in `tests/test_geobench2.py`:
   - header parsing;
   - label maps;
   - dB conversion;
   - the date rule never reads labels.
2. **Task specs** in `src/eoup/data/tasks.py`:
   - four `TaskSpec`s; the `geobench` field is generalized to a reader name;
   - `TaskData` returns S1 for Kuro Siwo;
   - a per-task `train_windows_per_chip=1`, applied in `cache_inputs.py`.
3. **PANGAEA wrapper** for the UPerNet arms (like `geobench_pangaea.py`), plus four configs in `configs/pangaea/dataset/`.
4. **Save the conv heads** in `train_heads.py` and load them in `evaluate_test.py`.
5. **Batched Upsample Anything fitting.** Fit B windows at once, with independent kernels per window and a summed loss,
   so each window's fit is unchanged. A test checks that batched and single fits agree on 8 windows. The 51-step fit is
   launch-bound today (1.9 s per window on an H100), so batching should cut its cost several-fold. If the agreement
   test fails, the existing single fits are used.
6. **Data checks on CPU, recorded in `docs/data.md`:**
   - FTW band order (GEO-Bench-2 says R, G, B, NIR);
   - CloudSEN12's 13th and 14th bands;
   - Kuro Siwo's mask codes (0 no water, 1 permanent water, 2 flood, 3 no data) and its invalid-data mask;
   - PASTIS dates and band order;
   - how many PASTIS chips have no cloud-free summer date.
7. **Report scripts:** the four tasks are added to `base_report_summary.py` and `base_report_figures.py`.

## 4. Pre-registered comparisons (fixed now, before any number)

- **Primary metric:** boundary F1 at 1 px. mIoU and mF1 are reported alongside; BF1 at 2 px, boundary precision and recall go in the CSVs.
- **Primary comparisons:** ours vs bilinear, vs no upsampling, vs the best fixed method (chosen on validation), and vs JAFAR.
  - Paired bootstrap over chips, 1,000 resamples, 95% intervals.
  - Every result is reported, whether it favours us or not.
- **Stated expectation:**
  - large BF1 gains over bilinear on FTW and Kuro Siwo;
  - smaller gains, with low boundary precision (false edges), on PASTIS, as on SA-crop;
  - on Kuro Siwo, ours may tie the joint bilateral filter, as on Sen1Floods11 S1.
- **Protocol:** validation first, then a gate report (`docs/gates/G2d_val.md`), then test scored once with the validation choices (D38 rules).

## 5. Jobs and cost

Speeds are measured on TerraMind-base:
- SA-crop chain in J16;
- literature methods and UPerNet arms in J18;
- Upsample Anything fits in J10 and J14.

Billed GPU-hours assume the 4 GPUs of each node are kept busy.

**Linear heads, all methods, validation + test (measured speeds, before batching Upsample Anything):**

| Dataset | Windows train / val / test | Upsample Anything (fit + apply) | Conv head | Other methods, caching | Total |
| --- | --- | --- | --- | --- | --- |
| FTW | 4,000 / 4,000 / 8,000 | 8.4 + 2.2 | 1.5 | 2.1 | 14.2 |
| CloudSEN12 | 4,000 / 4,815 / 8,775 | 9.3 + 2.4 | 1.5 | 2.3 | 15.5 |
| Kuro Siwo | 4,000 / 1,000 / 2,000 | — (needs RGB) | 1.5 | 0.9 | 2.4 |
| PASTIS | 1,455 / 482 / 496 | 1.3 + 0.3 | 0.5 | 0.6 | 2.7 |
| **Total** | | **24.0** | **5.0** | **5.9** | **34.8** |

Upsample Anything is about 70% of the cost. With a 3× batching speed-up the fits drop from 19 to about 6 GPU-h, and the
total from 35 to about 22.

**UPerNet references (80 epochs, PANGAEA defaults; GPU-h per seed):**

| Dataset | Plain | + ours | + raw bands |
| --- | --- | --- | --- |
| FTW | 0.55 | 1.60 | 0.72 |
| Kuro Siwo | 0.55 | 1.60 | 0.72 |
| CloudSEN12 | 0.63 | 1.83 | 0.83 |
| PASTIS | 0.20 | 0.58 | 0.27 |
| **Per seed** | **1.9** | **5.6** | **2.5** |

UPerNet options:
- plain + ours, 1 seed: **7.5**;
- plain + ours, 3 seeds: **22.6**;
- all three arms, 3 seeds (as Part 2c): **30.2**.

**Jobs:**

| Job | What it does, in plain words | GPU-h |
| --- | --- | --- |
| Download + checks | Login node: download the four datasets, check bands, units and labels, write the reader and tests. | 0 |
| J20, smoke test (1 node, ≈ 20 min) | Every new piece on 50 chips per dataset with production settings. Measures batched vs single Upsample Anything speed and checks that their outputs agree. One UPerNet epoch per dataset. | ≈ 1.3 |
| J21, validation (1 node, ≈ 8 h) | Caches; Upsample Anything fits for train and validation; all linear heads; UPerNet arms; validation scoring. Then the gate report goes to the PI. | ≈ 60% of the rest |
| J22, test (1 node, ≈ 4 h) | Upsample Anything fits for test; every saved head and decoder scored once on test. | ≈ 40% of the rest |

**Scenarios (billed GPU-h; core-h = GPU-h × 16):**

| Scenario | Contents | Measured speed | If batching works (≈ 3×) | Share of the 2,075 core-h left |
| --- | --- | --- | --- | --- |
| **A (recommended)** | all methods incl. Upsample Anything; UPerNet plain + ours, 1 seed | ≈ 44 | ≈ 31 | 34% (24%) |
| B, lean | as A without Upsample Anything | ≈ 20 | ≈ 20 | 15% |
| C, as Part 2c | as A; UPerNet all three arms, 3 seeds | ≈ 67 | ≈ 54 | 52% (42%) |

Proposed cap: **A with a 45 GPU-h cap** (720 core-h). If batching does not work, the smoke test shows it before the
long job, and I report back before J21 if its estimate exceeds the cap.

**Budget warning.** The account had **2,075 core-h (≈ 130 GPU-h) left on 2026-12-01** for the whole group until
2027-06-30, down from 3,647 the day before (most of the drop was other members). Scenario A at measured speed uses a third
of it. Please check with the group before approving.

**Disk:** about 75 GB of data, plus base caches of roughly 200–300 GB while the work runs. The caches are deleted after the
report, as in D51.

## 6. Risks

- **Kuro Siwo is radar only,** where our method is weakest (it tied JBU on Sen1Floods11 S1). The expectation is written down in section 4 so that a weak result is reported, not explained away.
- **PASTIS chips are mostly padding** (128 px content in a 224 window). The encoder sees zeros around the chip; every method gets the same input. If the numbers look broken (e.g. bilinear far below the perfect-patch-label ceiling's pattern on other tasks), I report it before test.
- **The cloud proxy for the date rules** may pick a cloudy date where all dates are cloudy. I report how many chips that affects (CPU check).
- **Upsample Anything batching** might not reproduce single fits exactly. If it fails the agreement test, the single fits are used at the measured cost.

## 7. Decisions for the PI

1. **Scope:** scenario A, B or C (recommended: A, cap 45 GPU-h).
2. **UPerNet references:** plain + ours, 1 seed (recommended; UPerNet is a reference only, D51), or 3 seeds, or all three arms with 3 seeds.
3. **Kuro Siwo labels:**
   - **Option (a), recommended:** merge permanent water and flood into "water" (binary, the same task as Sen1Floods11).
   - **Option (b):** keep the benchmark's 3 classes.

   From a single post-flood radar image, permanent water and flood look the same; telling them apart needs the pre-flood images, which our single-date protocol does not use. Under (b), the line between permanent water and flood would add boundaries that no single-date method can see.
4. **Confirm the protocol choices in section 2:** one date per chip by the cloud proxy; one training window per chip; PASTIS zero-padding; saved conv heads.

**PI answers (2026-12-01, D52):**
1. Scenario A, cap 45 GPU-h.
2. UPerNet plain + ours, 1 seed.
3. Kuro Siwo keeps the benchmark's 3 classes.
4. The other protocol choices stand. PASTIS input size is still open: the PI asked whether the architecture can run on 128-px chips directly instead of zero-padding them to 224.
