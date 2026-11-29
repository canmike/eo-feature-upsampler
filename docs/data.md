# Data inventory (Part 1)

All datasets live in `data/` (gitignored). Splits are PANGAEA's, except BioMassters (D15).
Chips are cut into fixed 224×224 windows (D3); TerraMind sees each dataset's bands mapped to
its own modalities and standardized with its pretraining statistics (D6).

## Evaluation datasets

| Task | Source | On disk | Chips train / val / test | Chip size | Bands used (units) | TerraMind modality | S1 product | Georeferenced |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Sen1Floods11 | GCS `sen1floods11`, hand-labelled subset only (D13) | 1.7 GB, 1,343 files | 252 / 89 / 90 | 512² | S2 L1C B1–B12 incl. B10 (DN = reflectance × 1e4); S1 VV, VH (dB) | S2L1C + S1GRD | GRD (Google Earth Engine σ0, same processing as SSL4EO-S12) | yes (EPSG:4326) |
| AI4SmallFarms | DANS `doi:10.17026/dans-xy6-ngg6` | 154 MB | 42 / 8 / 10 (2 scenes without mask dropped, D17) | ~500–760², variable | S2 B2, B3, B4, B8 (DN) | S2L2A | — | yes (UTM) |
| MADOS | Zenodo 10664073 | 5.7 GB, 56,063 files | 1,433 / 642 / 728 | 240² | S2 B1–B8A, B11, B12; ACOLITE Rayleigh-corrected reflectance (`rhorc`, 0–1), × 1e4 | S2L2A (approximate: rhorc is neither L1C nor L2A) | — | no (placeholder transform) |
| HLS Burn Scars | Hugging Face `ibm-nasa-geospatial/hls_burn_scars` | 5.2 GB | 486 / 54 / 264 | 512² at 30 m | HLS B2, B3, B4, B8A, B11, B12 (reflectance 0–1), × 1e4 | S2L2A | — | yes (UTM) |
| BioMassters | Hugging Face `nascetti-a/BioMassters`, March only (D14) | 30 GB, 33,881 files | 7,820 / 869 / 2,773 (D15) | 256² | S2 L2A B2–B12 without B1/B9 (DN; CLP band dropped); S1 ascending VV, VH (dB) | S2L2A + S1GRD | assumed GRD (not documented; flat terrain) | no |
| m-cashew-plant (GEO-Bench, Part 2b) | Hugging Face `recursix/geo-bench-1.0`, `segmentation_v1.0/m-cashew-plant.zip`, read in place (D42) | 1.3 GB, 1 file | 1,350 / 400 / 50 | 256² | S2 B1–B12 without B10 (reflectance × 1e4, one date 2019-11-15); B8A dropped (copy of B8 in the source) | S2L2A | — | yes (UTM 31N) |
| m-SA-crop-type (GEO-Bench, Part 2b) | same, `m-SA-crop-type.zip` (D42) | 1.4 GB, 1 file | 3,000 / 1,000 / 1,000 | 256² | S2 B1–B12 without B10, stored as 8-bit reflectance × 255 (inferred, D42), × 1e4/255 | S2L2A | — | yes (UTM 34N) |

Notes:
- **Labels.** Sen1Floods11, HLS: −1 = no data (ignored). MADOS: 0 = unlabelled → −1 after
  PANGAEA's shift; 15 classes. AI4SmallFarms: class 1 is a dense network of thin **field
  boundaries** (18–46% of pixels), despite PANGAEA's config naming it "Crop Field"; trained as
  a 2-class softmax (D19). BioMassters: above-ground biomass in Mg/ha (0–~480; mean 66,
  std 71); 16-px patch means already have RMSE 51 against the per-pixel labels.
- **Missing modalities (D16).** BioMassters: 518 training and 60 validation chips have no
  March S2 file; a few have no S1. Those chips are only used in the subsets they have.
- **Clouds.** Many Sen1Floods11 chips are partly or fully cloudy (that is where S1 helps).
  BioMassters' March scenes are largely snow-covered (34% of RGB guidance pixels saturate).
- **RGB guidance (D18, step 1.9).** One conversion for all tasks: B4/B3/B2 clipped to
  [0, 3000] DN. MADOS images are very dark (open water, mean RGB 31/255), which gives the
  released upsamplers little contrast. Figure: `results/figures/step_1_9_rgb.png`.
- **Resizing.** No dataset is resized. Chips smaller than 224 px along an axis would be padded
  (labels with the ignore index); none of the Part 1 datasets needs it.

**GEO-Bench labels (D42).** Class 0 ("no data") is ignored in both datasets, and so is m-cashew-plant's
"uncertain" (class 6, absent from the files we checked). The other classes are renumbered from 0:
- m-cashew-plant: well-managed plantation, poorly-managed plantation, non-plantation, residential,
  background (5 classes; 4.9% of pixels ignored);
- m-SA-crop-type: Lucerne/Medics, planted pastures, fallow, wine grapes, weeds, small grain grazing,
  wheat, canola, rooibos (9 classes; 42% of pixels ignored).
GEO-Bench's own scores count class 0 as a class, so our mIoU is not comparable to GEO-Bench's leaderboard.

## Training-data overlap (step 1.2)

TerraMesh training tiles whose centre lies within 5 km (+ 1.87 km, half a tile diagonal) of
any georeferenced evaluation chip of any split are listed in `data/terramesh_exclude.parquet`
and must not be used in Part 2: **67,306 of 8,929,841 tiles** (Sen1Floods11 9,948; HLS 55,120;
AI4SmallFarms 2,238). MADOS and BioMassters chips are not georeferenced, so their overlap
cannot be checked (MADOS is open ocean and BioMassters Finnish forest: TerraMesh's land-cover
balancing in step 2.1 makes exact duplicates unlikely, but this is not verified).

## TerraMesh (steps 1.5, 1.6)

Validation shard `ssl4eos12_shard_000001` (1,000 samples, 264×264 px) for S2L2A, S2RGB,
S1GRD and S1RTC; the first 500 samples are used. The full training metadata
(`train_metadata.parquet`) is used for step 1.2. Shards need zarr 2.18 (D12).

## Reference images for step 1.5

Imagenette (imagenette2-320) validation set, an ImageNet subset (D7); 500 images,
centre-cropped and resized to 224².
