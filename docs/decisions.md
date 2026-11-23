# Decision log

One entry per decision that departs from, or fills a gap in, [RESEARCH_PLAN.md](RESEARCH_PLAN.md).
Fields: date, step, decision, reason, approved by. "PI (plan)" means the PI approved it as part of
[PART1_PLAN.md](PART1_PLAN.md) on 2026-11-23.

| ID | Date | Step | Decision | Reason | Approved by |
| --- | --- | --- | --- | --- | --- |
| D1 | 2026-11-23 | 1.4, 1.8, 1.10–1.13 | Head-only methods run in our own head trainer (`eoup.eval`), on cached tensors. PANGAEA supplies datasets and splits, and runs the UPerNet and UNet references (1.1, 1.14). | Makes the 15 GPU-h cap reachable; every head-only method gets identical code and windows. | PI (plan) |
| D2 | 2026-11-23 | 1.10, 1.13 | Each upsampler is cached per window as a local weight map: P×P patch weights per pixel (AnyUp P=5, NAF P=9, Upsample Anything chosen by measured mass), stored in fp16. Pixel logits = weights · patch logits. Unit tests check exactness against each method's own output. | AnyUp, NAF and Upsample Anything output exact weighted averages of patch features, so a frozen upsampler + linear head is fully described by these weights. | PI (plan) |
| D3 | 2026-11-23 | all head steps | Fixed 224×224 windows instead of PANGAEA's random crops. Train: `max(1, round(L/224))` evenly spaced windows per axis. Val: `ceil(L/224)` per axis, logits averaged over overlaps. Same for every head-only method. | Random crops would make caching impossible; equal treatment of all methods. | PI (plan) |
| D4 | 2026-11-23 | 1.1 | Reproduction check on the overlap with our tasks: TerraMind-B + UPerNet, 1 seed, on **validation**, against the per-dataset TerraMind-B numbers (test split): HLS Burn Scars 82.42, MADOS 69.52, Sen1Floods11 90.62 (TerraMesh paper, Table 3) and AI4SmallFarms 28.12 (TerraMind paper, PANGAEA table). Pass: within 3 mIoU on each. | The plan's 66.6% is the TerraMesh-paper mean over BurnSr, MADOS, PASTIS, Sen1Floods11, CTM-SS and SpaceNet7 (= 66.58). PASTIS and CTM-SS are multi-temporal and SpaceNet7 is Maxar; reproducing all six costs too much. Validation vs. published test numbers, hence a 3-point tolerance. | PI (plan) |
| D5 | 2026-11-23 | 1.14 | UPerNet and UNet references with 1 seed at G0; 3 seeds in step 2.9. | Budget; at G0 they are context, not claims. | PI (plan) |
| D6 | 2026-11-23 | 1.1 | TerraMind inputs: each dataset's bands are mapped to the closest TerraMind modality (S2L1C/S2L2A, S1GRD/S1RTC), converted to TerraMind units and standardized with TerraMind's pretraining statistics, not PANGAEA's per-dataset statistics. Mapping in `docs/data.md`. | Features should follow TerraMind's (and TerraMesh's) input distribution. | PI (plan) |
| D7 | 2026-11-23 | 1.5 | DINOv2 ViT-S/14 reference on 500 Imagenette (imagenette2-320) validation images instead of ImageNet validation. | ImageNet is not available locally and is gated on Hugging Face; Imagenette is an ImageNet subset. | PI (plan) |
| D8 | 2026-11-23 | head training | AdamW, lr 1e-4, weight decay 0.05, batch 8, 80 epochs, lr ÷10 at 60% and 90%. | PANGAEA's actual setting (the plan says "Adam" but intends PANGAEA's settings). | PI (plan) |
| D9 | 2026-11-23 | 1.1, 1.14 | PANGAEA runs never score the test split (override or patch in `patches/`); PANGAEA runs in bf16. | No-test rule before G2; budget. | PI (plan) |
| D10 | 2026-11-23 | 1.7 | Step 1.7 runs first; expensive methods may be restricted to primary tasks if timings require. | Budget. | PI (plan) |
| D11 | 2026-11-23 | setup | Python 3.12 instead of 3.11. | terratorch 1.2.14 needs torchgeo ≥ 0.10, which needs Python ≥ 3.12. natten 0.20.1 has cp312 wheels for torch 2.7.0+cu128. | engineering |
| D12 | 2026-11-23 | setup | zarr pinned to 2.18.0 and numcodecs to 0.15.1. | Required by the TerraMesh shards (dataset README). | engineering |
| D13 | 2026-11-23 | 1.1 | Sen1Floods11: only the hand-labelled subset is downloaded (own GCS prefix filter instead of PANGAEA's whole-bucket download). | PANGAEA uses only the hand-labelled split; the full bucket wastes space and inodes. | engineering |
| D14 | 2026-11-23 | 1.1 | BioMassters: the public S3 bucket returns 403, so the Hugging Face split archives are downloaded and only PANGAEA's single date (month index 06 = March) is extracted. | No other source; keeps 28 GB of the 216 GB. | engineering |
