# Plan: setup and Part 1 (checks before training any upsampler), up to gate G0

## Context

The repo contains only [docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md) and [CLAUDE.md](CLAUDE.md). This
plan covers everything up to gate G0:

- **Setup:** environment, external code, downloads.
- **Part 1, steps 1.1–1.14:** evaluation pipeline, baselines, and the four diagnostic questions.
- **The G0 report:** written at the end; then we stop for PI approval.

The hard constraint is the PI's cap of **under 15 billed GPU-hours** for setup plus Part 1.
JURECA dc-hwai bills whole 4-GPU nodes, so that is 3.75 node-hours. A naive Part 1 would blow
the cap. It has about 10 methods × 5 tasks × 3 seeds × 80-epoch heads, and each training step
would run an upsampler. The design below makes all expensive work happen once per chip.

### What the research found (and what it changes)

- **PANGAEA** ([pangaea-bench](https://github.com/VMarsocci/pangaea-bench)):
  - It already has all five datasets, UPerNet and UNet decoders, and a `terramind_encoder.py`.
    That encoder only has a large-model config pointing at local weights, and it always maps
    optical input to S2L2A.
  - We add tiny and base through TerraTorch's registry: `terramind_v1_tiny` (dim 192, 12 blocks)
    and `terramind_v1_base`.
  - Its optimizer is **AdamW** with weight decay 0.05; the research plan says "Adam".
  - Its train pipeline also **scores the test split after training**. This must be disabled
    (rule: no test before G2).
  - BioMassters has no auto-download.
- **Reference numbers for the step 1.1 check.** The research plan's "66.6% average over six
  tasks" cannot be traced to a source. The TerraMind paper (arXiv 2504.11171, PANGAEA table) has
  per-dataset numbers for frozen TerraMind-B with UPerNet: **HLS Burn Scars 82.42, MADOS 69.52,
  Sen1Floods11 90.62, AI4Farms 28.12** (mIoU, test split). We check against these instead.
- **AnyUp** (code read):
  - The output is `attn @ raw_features`. `attn` is averaged over heads and masked to a window of
    ±0.1 of the image size, which is **at most 5×5 patches** on a 14×14 grid.
  - `CrossAttention(store_attn=True)` returns the weights directly. Use `use_natten=False`: this
    is the paper version, and it gives exact weights.
  - Weight files: `anyup_paper.pth` and `anyup_multi_backbone.pth`, both loaded through
    torch.hub.
- **NAF:**
  - Keys come from the image only, the values are the features, and the neighbourhood is
    **9×9 patches**.
  - `NAF.forward(..., return_weights=True)` returns the weights.
  - It needs NATTEN. Its tested pair is torch 2.7.0+cu128 with natten 0.20.1.
- **Upsample Anything:** official code now exists (`seominseok0429/Upsample-Anything_Pytorch`).
- **TerraMesh** (Hugging Face): validation shards hold about 600 MB each per modality. One
  `ssl4eos12` shard (S2L2A + S1GRD) and one `majortom` shard (S2L2A + S1RTC) are enough for 500
  tiles. `train_metadata.parquet` (1.9 GB) holds the tile locations for step 1.2.
- **Machine:**
  - The login node has 2× Quadro RTX 8000. We use them only for smoke tests that take seconds;
    they do not support bf16.
  - The driver is 620.70, so cu128 wheels work.
  - ImageNet is not available locally.

## Key design decisions

Each decision below gets an entry in `docs/decisions.md` on day 1.

| # | Decision | Why |
| --- | --- | --- |
| D1 | **Head-only methods** (steps 1.4, 1.8, 1.10–1.13) run in our own lightweight head trainer, on cached tensors. PANGAEA supplies datasets and splits, and runs the UPerNet and UNet references (1.1, 1.14). | It makes the cap reachable, and every head-only method gets identical code and windows. |
| D2 | **Each upsampler is cached as a per-pixel local weight map**: P×P weights over the patches around each pixel (P=5 for AnyUp, 9 for NAF, chosen per method for Upsample Anything; fp16). Pixel logits = weights · per-patch logits. For a small convolutional head, full upsampled features are rebuilt on the GPU from the weights and the patch features. | AnyUp, NAF and Upsample Anything are all exact weighted averages (step 1.8). Head training then costs almost nothing per step. Exactness is checked by unit test. |
| D3 | **Fixed 224×224 windows instead of random crops.** Train: `max(1, round(L/224))` evenly spaced windows per axis. Validation: `ceil(L/224)` windows per axis, with logits averaged where windows overlap (sliding-window inference). Applied to all head-only methods. | Random crops would make caching impossible. All methods are treated the same way. |
| D4 | **Step 1.1 check:** TerraMind-B with UPerNet on 4 of our tasks, 1 seed, on **validation**. Pass if each task is within 3 mIoU of the TerraMind paper's test numbers above. | The 66.6 figure cannot be traced. The tolerance is wider because published numbers are on test and the no-test rule applies. |
| D5 | **Step 1.14 references** (TerraMind-tiny with UPerNet, UNet from scratch): **1 seed** at G0; 3 seeds come in step 2.9. | Budget. At G0 they are context, not claims. |
| D6 | **TerraMind inputs.** Each dataset's bands are mapped to the closest TerraMind modality (S2L1C or S2L2A, S1GRD or S1RTC) and converted to TerraMind units. Inputs are standardized with TerraMind's pretraining mean and std (`v1_pretraining_mean`/std in TerraTorch), not PANGAEA's per-dataset statistics. Missing bands are handled with TerraTorch's `bands` subsetting. The mapping is recorded in `docs/data.md`. | Features should match the distribution TerraMind (and later TerraMesh) uses. Example: Sen1Floods11 S2 is L1C, so it maps to S2L1C. |
| D7 | **Step 1.5 high reference:** DINOv2 ViT-S/14 on 500 Imagenette validation images (an ImageNet subset), instead of ImageNet validation. | ImageNet is not available locally and is gated on Hugging Face. |
| D8 | **Optimizer: AdamW,** learning rate 1e-4, weight decay 0.05, batch size 8, 80 epochs, learning rate ÷10 at 60% and 90% of training. | This is PANGAEA's actual setting, which is what the research plan intends. |
| D9 | **PANGAEA runs never score the test split:** an override or a small patch in `patches/`. **bf16** for PANGAEA runs. | The no-test rule, and the budget. |
| D10 | **Run step 1.7 first** (CPU, labels only). Expensive methods (Upsample Anything) can then be restricted to primary tasks if the smoke-test timings require it. | Budget. |

## Compute budget (billed GPU-hours; 1 node-hour = 4 GPU-hours)

| Job | Contents | Wall-time limit | GPU-h |
| --- | --- | --- | --- |
| J1 | Step 1.1 check (TerraMind-B with UPerNet: Sen1Floods11, HLS, MADOS, AI4SmallFarms; one per GPU) + timing probes for feature extraction and each weight-map extraction | 30 min | 2 |
| J2 | Caching: TerraMind-tiny patch features for every task, train+val, and every allowed modality subset; input bands; weight maps for AnyUp ×2 files, the AnyUp random-guidance control, NAF and Upsample Anything; forward passes for steps 1.5 and 1.6 | 45 min | 3 |
| J3 | Head training, 3 seeds, packed across 4 GPUs: steps 1.4, 1.10 (+ control), 1.12 (linear and small convolutional heads), 1.13; plus evaluation-only steps 1.8 and 1.11 (filter grid search on validation) | 45 min | 3 |
| J4 | Step 1.14: TerraMind-tiny with UPerNet ×5 tasks and UNet ×5 tasks, 1 seed; the two BioMassters runs on their own GPUs | 60 min | 4 |
| | Reserve: reruns, failures | | 3 |
| | **Total** | | **≤ 15** |

- J2 and J4 do not depend on each other. Both are submitted right after J1 passes, so their
  queue waits overlap.
- After J1, I re-estimate J2–J4 from the measured throughput. If the forecast exceeds 15
  GPU-hours, cut in this order:
  1. step 1.14 limited to the primary tasks;
  2. Upsample Anything limited to the primary tasks;
  3. UNet dropped in favour of UPerNet only.
- Spend is tracked from `sacct` with `scripts/compute_spend.py`, and reported after every job.

## Setup (login node; no GPU budget)

1. **Environment.**
   - Install uv into `~/.local/bin`, then create `.venv` with Python 3.11 (managed by uv).
   - Install torch 2.7.0+cu128 and natten 0.20.1+torch270cu128, terratorch, timm, hydra-core,
     rasterio, geopandas, webdataset, zarr, pandas and pytest.
   - Install PANGAEA, AnyUp, NAF and Upsample Anything from `third_party/` in editable mode.
   - Pin everything in `pyproject.toml` and `uv.lock`.
2. **External code:** clone pangaea-bench, anyup, NAF and Upsample-Anything_Pytorch into
   `third_party/`, and record their commits in `third_party/COMMITS.md`.
3. **Job tooling:**
   - `jobs/env.sh`: activates the venv; sets `PROJECT_ROOT`, the HF and torch caches,
     `HF_HUB_OFFLINE=1` inside jobs, and `PYTHONPATH`.
   - `jobs/_sbatch_header.sh` conventions.
   - `scripts/wait_job.sh <jobid>`: polls `sacct` until the job ends, then prints its state and
     the log tail. This is the background checker, run through Monitor or in the background.
4. **Downloads** (in the background, in parallel, logged):
   - Weights: TerraMind-1.0-tiny and base (Hugging Face), both AnyUp files, NAF, and DINOv2
     ViT-S/14 (timm).
   - Datasets, each with its PANGAEA downloader: Sen1Floods11 (hand-labelled, GCS), MADOS
     (Zenodo), HLS Burn Scars (Hugging Face), AI4SmallFarms (DANS).
   - BioMassters: **only the PANGAEA single-date month** of S1 and S2, plus labels. Prefer
     per-file download from the public S3 bucket using the metadata CSV; otherwise download the
     Hugging Face split zips and extract only that month.
   - TerraMesh: 2 validation shards per modality, plus `val_metadata.parquet` and
     `train_metadata.parquet`.
   - Imagenette validation set.
5. **Data inventory** in `docs/data.md`, one row per dataset: source, size on disk, chips per
   split, bands and units, mapped TerraMind modality, S1 product (GRD or RTC; G0 item 5), and
   whether the chips are georeferenced.
6. **Skeleton:** create `src/`, `tests/`, `configs/`, `results/`, `docs/decisions.md` (D1–D10)
   and `docs/gates/`.

## Code to write (small modules, reused by every step)

| Module | Purpose |
| --- | --- |
| `src/data/tasks.py` | Task registry around PANGAEA dataset classes: splits, allowed modality subsets, band and unit mapping to TerraMind (D6), main class. Refuses `split="test"` without `allow_test=True`. |
| `src/data/windows.py` | Train window grid and validation sliding windows with overlap merging (D3). |
| `src/data/rgb.py` | Step 1.9 S2 RGB guidance image: TerraMind's S2RGB conversion if it can be found in TerraTorch, otherwise clip reflectance to [0, 0.3] and scale to 0–255; then ImageNet normalization. |
| `src/encoders/terramind.py` | Frozen TerraMind tiny or base through the TerraTorch registry. Standardizes inputs and returns the last layer as a 14×14×D map; S1 and S2 features merged by mean. |
| `src/eval/pangaea_terramind.py` + `configs/pangaea/encoder/terramind_{tiny,base}.yaml` | PANGAEA `Encoder` subclass wrapping the module above, for the UPerNet runs. |
| `src/upsamplers/weight_maps.py` | `LocalWeightMap` (P×P weights per pixel) with `apply(patch_values)`. Extractors: bilinear (analytic), AnyUp (`store_attn`), NAF (`return_weights`), Upsample Anything (fit per window, then apply to one-hot patch features). `verify()` compares against the method's own output. |
| `src/baselines/filters.py` | Guided filter (He et al., 2013) and joint bilateral upsampling (Kopf et al., 2007) in torch. Guidance: S2 RGB, or S1 VV/VH when only S1 is present. |
| `src/eval/heads.py` | Linear head (through the weight map applied to patch logits), small convolutional head (two 3×3 conv layers with 64 channels and ReLU, then 1×1), linear head on [features, raw bands]. Trainer with the D8 settings. |
| `src/eval/metrics.py` | mIoU; per-class precision, recall, IoU and F-score; confusion matrix; main-class IoU; boundary F1 at 1 and 2 px; RMSE, MAE, bias, error by target quantile. All per chip. |
| `src/eval/bootstrap.py` | Paired bootstrap over chips: 1,000 resamples; mean gain and 2.5–97.5 percentile range. |
| `src/eval/records.py` | Run JSON (config, commit, seed, checksums, times, GPU, peak memory), the long-format results CSV, per-chip CSVs. |
| `scripts/step_1_X_*.py` | One thin entry point per step. Each reads `configs/step_1_X.yaml`, so head steps share one trainer. |

## Part 1, step by step

| Step | What I do | Where it runs | Output |
| --- | --- | --- | --- |
| 1.1 | Encoder wrappers, band mapping, resize logging, S1 product per dataset; the check (D4) | code on the login node; check in J1 | `docs/data.md`, `results/step_1_1.csv` |
| 1.2 | Fix seeds and splits. Compute chip footprints and the TerraMesh train tiles within 5 km (`train_metadata.parquet`). List datasets that are not georeferenced. | login, CPU | `data/terramesh_exclude.parquet`, `docs/data.md` |
| 1.3 | Metrics and bootstrap, with tests against sklearn and hand-computed cases | login | `src/eval/*`, `tests/` |
| 1.7 | Labels → per-patch fractions or means → bilinear upsampling → score. Rank tasks; mark tasks under 3 IoU points secondary. **Done first** (D10). | login, CPU | `results/step_1_7.csv` |
| 1.9 | RGB conversion; inspect 5 images per task | login | `results/figures/step_1_9_*.png` |
| 1.5 | Magnified-crop consistency: TerraMind S2-only and S1-only on 500 TerraMesh tiles; DINOv2 on Imagenette; normalized scores | forward passes in J2; analysis on login | `results/step_1_5.csv` + decision |
| 1.6 | Sub-patch shifts: s(d) for d = 0…16 and the ratio r | J2 + login | plot, `results/step_1_6.csv` + decision |
| 1.4 | Bilinear upsampling + linear head, every task and subset, 3 seeds | J3 | baseline for every comparison |
| 1.10 | E0 with both AnyUp weight files and S2 RGB guidance; random-guidance control | caching J2, heads J3 | gains with 95% intervals |
| 1.12 | Raw-band concatenation: linear and small convolutional heads | J3 | gains |
| 1.13 | NAF and Upsample Anything, as step 1.10 | J2 + J3 | gains |
| 1.8 | Reachability with the exact AnyUp window per pixel (k ≤ 5) and the step 1.4 head; regression by clipping to the window's range | J3 (evaluation only) | the best score an averaging upsampler can reach, per task |
| 1.11 | Step 1.4 patch logits → bilinear → guided filter or joint bilateral upsampling; grid search on validation | J3 (evaluation only) | gains |
| 1.14 | TerraMind-tiny with UPerNet and UNet from scratch (D5) | J4 | reference rows |

## Gate G0

Write `docs/gates/G0.md`, then stop and wait for the PI's approval. It contains:

1. Which training objective runs first (steps 1.5, 1.6).
2. Primary and secondary tasks (step 1.7).
3. Proposed minimum gain per task, as a fraction of the step 1.7 distance (for the PI to fix),
   and the proposed UPerNet margin.
4. Whether step 2.5 adds a run initialized from published AnyUp weights (step 1.10).
5. S1 product per dataset.
6. Per task, the best validation score among E0, NAF, Upsample Anything, the two filters and
   raw-band concatenation.

It also covers: the result of the step 1.1 check, the cost table (GPU-hours spent against the
cap), every entry in the decision log, and anything surprising.

## Verification

- **Unit tests** (`pytest`, login node):
  - Metrics match sklearn.
  - The bootstrap gives the right interval on synthetic data.
  - Bilinear `LocalWeightMap` equals `F.interpolate`.
  - **Each extracted weight map, applied to the features, reproduces the method's own output**
    (relative error under 1e-3). This is tested for AnyUp, NAF and Upsample Anything on real
    windows.
  - A linear head applied to upsampled features equals upsampling of the patch logits.
  - Label downsampling (step 1.7) is exact on toy maps.
  - Window merging covers every pixel exactly once in the weighting.
- **Pipeline:** the step 1.1 check passes (D4). The E0 random-guidance control is reported. The
  bilinear head beats a trivial baseline (majority class, or the mean value).
- **Smoke tests before every GPU job:** a few chips per task on the login GPU, fp32, in seconds.
- **Budget:** `scripts/compute_spend.py` after each job; the total must stay under 15 GPU-hours.
- **Records:** every run has a run JSON, rows in the long-format CSV, and per-chip scores.
  Commit before each sbatch.

## Risks and fallbacks

- **natten and torch do not match.** Pin NAF's tested pair. If it still fails, use NAF's
  non-NATTEN path if it has one, or report NAF as missing at G0.
- **The BioMassters download is too slow or too large.** Download only the selected month. If
  that is impossible, BioMassters joins at Part 2, and I report it.
- **PANGAEA hard-codes evaluation on test.** Patch it in `patches/` and add a test that fails if
  test is ever loaded.
- **The step 1.1 check fails.** Debug the units and band mapping first; it is the most likely
  cause. No head results are trusted until the check passes.
- **Disk.** The weight-map caches come to about 0.5 TB in `cache/`, as a few large files per
  task and method. Project1 has 14 TB free.

---

**Summary for the PI:** Set up the environment and data on the login node at no GPU cost. Run
every Part 1 check (1.1–1.14) within the 15 GPU-hour cap: compute TerraMind features and each
upsampler's per-pixel averaging weights once per chip, so the 80-epoch heads are nearly free.
Then deliver a G0 report that fixes the training objective, the primary tasks, the minimum
gains and the S1 product.
