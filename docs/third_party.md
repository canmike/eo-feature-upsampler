# External code

Cloned into `third_party/` (gitignored). Wrapped from `src/eoup/`, never edited in place; unavoidable changes live in `patches/`.

| Repo | Commit | Commit date | Installed as | Used for |
| --- | --- | --- | --- | --- |
| [VMarsocci/pangaea-bench](https://github.com/VMarsocci/pangaea-bench) | `ca19b837a167` | 2025-07-17 | editable package `pangaea` | datasets, splits, UPerNet/UNet |
| [wimmerth/anyup](https://github.com/wimmerth/anyup) | `351807a9c428` | 2026-04-17 | editable package `anyup` | E0, basis of our model |
| [valeoai/NAF](https://github.com/valeoai/NAF) | `37f2dfc180f2` | 2026-04-10 | loaded from path (top-level package is `src`) | NAF baseline |
| [seominseok0429/Upsample-Anything_Pytorch](https://github.com/seominseok0429/Upsample-Anything_Pytorch) | `39251463a8bb` | 2026-05-13 | loaded from path (top-level package is `src`) | Upsample Anything baseline |

## Pretrained weights

| File | Source | sha256 |
| --- | --- | --- |
| `anyup_multi_backbone.pth` | GitHub release | `b6cc407da8986c7e…` |
| `anyup_paper.pth` | GitHub release | `9d035c0f27114a6f…` |
| `naf_release.pth` | GitHub release | `c096c1ab2217a5c3…` |
| TerraMind_v1_tiny.pt, TerraMind_v1_base.pt | Hugging Face `ibm-esa-geospatial/TerraMind-1.0-{tiny,base}` (HF cache) | — |
| vit_small_patch14_dinov2.lvd142m | timm / Hugging Face (HF cache) | — |
