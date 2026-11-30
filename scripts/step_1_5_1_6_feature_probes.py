"""Steps 1.5 and 1.6: are TerraMind's features valid training targets for objectives A and B?

1.5 Magnified-crop consistency. F = enc(x) on a 224 window; G = enc(central 112 crop resized
    to 224). G, 2x2-average-pooled, should match the central block of F. Cosine similarity is
    normalized as (s - low) / (1 - low), low = cosine between random patches of different
    images. Reference: DINOv2 ViT-S/14 on Imagenette (D7). The crop is aligned to the patch
    grid ([48:160] for 16-px patches, [56:168] for 14-px patches).
1.6 Sub-patch shifts. s(d) = cosine between patch (i, j) of the window and of the window
    shifted right by d px, d = 0, 2, ..., 16; r = (1 - s(8)) / (1 - s(16)).

    python scripts/step_1_5_1_6_feature_probes.py [--n 500]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from eoup.data.rgb import imagenet_normalize  # noqa: E402
from eoup.data.terramesh import read_samples  # noqa: E402
from eoup.encoders.terramind import ENCODER, ENCODER_NAME, RUN_SUFFIX, TM_BANDS, TerraMindEncoder  # noqa: E402
from eoup.eval.records import RunRecord  # noqa: E402
from eoup.paths import DATA_ROOT, RESULTS_ROOT  # noqa: E402

SHIFTS = list(range(0, 17, 2))
AMP = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
RNG = np.random.default_rng(0)


def cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Cosine similarity along dim 1 of (B, C, ...) tensors."""
    return F.cosine_similarity(a.float(), b.float(), dim=1)


def random_pair_cosine(feats: torch.Tensor, n_pairs: int = 20000) -> float:
    """Low reference: cosine between patches at random positions of different images."""
    b, c, h, w = feats.shape
    flat = feats.permute(0, 2, 3, 1).reshape(b, h * w, c)
    i, j = RNG.integers(0, b, n_pairs), RNG.integers(0, b, n_pairs)
    keep = i != j
    pi, pj = RNG.integers(0, h * w, n_pairs), RNG.integers(0, h * w, n_pairs)
    return float(F.cosine_similarity(flat[i[keep], pi[keep]].float(), flat[j[keep], pj[keep]].float(), dim=1).mean())


def magnification(encode, images: torch.Tensor, patch: int, batch: int = 50) -> tuple[float, float]:
    """Mean cosine between pooled G and the central block of F, and the low reference."""
    n_crop = 112 // patch
    start = (224 // patch - n_crop) // 2  # patch index of the grid-aligned central crop
    sims, all_f = [], []
    for k in range(0, len(images), batch):
        x = images[k:k + batch].cuda()
        f = encode(x)
        crop = x[..., start * patch:(start + n_crop) * patch, start * patch:(start + n_crop) * patch]
        g = encode(F.interpolate(crop, size=x.shape[-2:], mode="bilinear", align_corners=False))
        g = F.avg_pool2d(g.float(), 2)
        sims.append(cosine(g, f[..., start:start + n_crop, start:start + n_crop]).mean((1, 2)).cpu())
        all_f.append(f.float().cpu())
    return float(torch.cat(sims).mean()), random_pair_cosine(torch.cat(all_f))


def shift_curve(encode, tiles: torch.Tensor, batch: int = 50) -> list[float]:
    """s(d) for horizontal shifts of a 224 window inside 264-px tiles."""
    y0 = (tiles.shape[-2] - 224) // 2
    out = []
    for d in SHIFTS:
        sims = []
        for k in range(0, len(tiles), batch):
            t = tiles[k:k + batch].cuda()
            f0 = encode(t[..., y0:y0 + 224, 0:224])
            fd = encode(t[..., y0:y0 + 224, d:d + 224])
            sims.append(cosine(f0, fd).mean((1, 2)).cpu())
        out.append(float(torch.cat(sims).mean()))
    return out


def terramind_encoder(modality: str):
    enc = TerraMindEncoder(ENCODER, modalities=(modality,)).cuda()

    def encode(x: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", dtype=AMP):
            return enc({modality: (x, TM_BANDS[modality])})[0]
    return encode


def dinov2_encoder():
    model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, img_size=224).cuda().eval()

    @torch.no_grad()
    def encode(x: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", dtype=AMP):
            tokens = model.forward_features(x)[:, model.num_prefix_tokens:]
        n = int(tokens.shape[1] ** 0.5)
        return tokens.transpose(1, 2).reshape(x.shape[0], -1, n, n)
    return encode


def imagenette(n: int) -> torch.Tensor:
    files = sorted((DATA_ROOT / "imagenette").glob("*/val/*/*.JPEG"))
    files = [files[i] for i in RNG.choice(len(files), n, replace=False)]
    imgs = []
    for f in files:
        im = Image.open(f).convert("RGB")
        s = min(im.size)
        im = im.crop(((im.width - s) // 2, (im.height - s) // 2, (im.width + s) // 2, (im.height + s) // 2)).resize((224, 224), Image.BICUBIC)
        imgs.append(torch.from_numpy(np.asarray(im)).permute(2, 0, 1))
    return imagenet_normalize(torch.stack(imgs))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=500)
    args = p.parse_args()
    record = RunRecord(run_id=f"step_1_5_1_6{RUN_SUFFIX}", step="1.5/1.6", method="feature_probe", encoder=ENCODER_NAME,
                       config={"n": args.n, "shard": "ssl4eos12_shard_000001", "shifts": SHIFTS})
    samples = read_samples(["S2L2A", "S1GRD", "S1RTC"], limit=args.n)
    rows_15, rows_16 = [], []
    for modality in ("S2L2A", "S1GRD", "S1RTC"):
        tiles = torch.from_numpy(np.stack([s.bands[modality] for s in samples])).float()
        tiles = torch.nan_to_num(tiles)
        encode = terramind_encoder(modality)
        y0 = (tiles.shape[-2] - 224) // 2
        sim, low = magnification(encode, tiles[..., y0:y0 + 224, y0:y0 + 224], patch=16)
        rows_15.append({"encoder": f"{ENCODER_NAME}/{modality}", "similarity": sim, "low": low})
        curve = shift_curve(encode, tiles)
        rows_16 += [{"encoder": f"{ENCODER_NAME}/{modality}", "shift_px": d, "s": s} for d, s in zip(SHIFTS, curve)]
        print(modality, rows_15[-1], dict(zip(SHIFTS, np.round(curve, 4))), flush=True)
    sim, low = magnification(dinov2_encoder(), imagenette(args.n), patch=14)
    rows_15.append({"encoder": "dinov2_vits14/imagenette", "similarity": sim, "low": low})
    print(rows_15[-1], flush=True)

    t15 = pd.DataFrame(rows_15)
    t15["normalized"] = (t15.similarity - t15.low) / (1 - t15.low)
    ref = t15.loc[t15.encoder.str.startswith("dinov2"), "normalized"].item()
    t15["gap_to_dinov2"] = ref - t15.normalized
    t15["objective_B_first"] = t15.gap_to_dinov2 > 0.2  # proposed threshold (plan step 1.5)
    t16 = pd.DataFrame(rows_16)
    ratio = t16.pivot(index="encoder", columns="shift_px", values="s")
    ratio = ((1 - ratio[8]) / (1 - ratio[16])).rename("r").reset_index()
    ratio["sub_patch_shifts_informative"] = ratio.r >= 0.1  # proposed threshold (plan step 1.6)
    RESULTS_ROOT.mkdir(exist_ok=True)
    t15.to_csv(RESULTS_ROOT / f"step_1_5{RUN_SUFFIX}.csv", index=False)
    t16.merge(ratio, on="encoder").to_csv(RESULTS_ROOT / f"step_1_6{RUN_SUFFIX}.csv", index=False)
    for _, r in t15.iterrows():
        record.add_metrics("terramesh_val", "val", r.encoder, {"magnification_normalized": r.normalized,
                                                               "magnification_cosine": r.similarity, "random_pair_cosine": r.low})
    for _, r in ratio.iterrows():
        record.add_metrics("terramesh_val", "val", r.encoder, {"shift_ratio_r": r.r})

    fig, ax = plt.subplots(figsize=(5, 3.5))
    for enc, g in t16.groupby("encoder"):
        ax.plot(g.shift_px, g.s, marker="o", label=enc.split("/")[1])
    ax.set(xlabel="horizontal shift (px)", ylabel="mean cosine s(d)", title="Step 1.6: TerraMind-tiny, sub-patch shifts")
    ax.axvline(8, color="grey", lw=0.5, ls="--")
    ax.legend()
    fig.tight_layout()
    (RESULTS_ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(RESULTS_ROOT / "figures" / f"step_1_6_shift_curve{RUN_SUFFIX}.png", dpi=150)
    record.finish()
    print(t15.to_string(index=False))
    print(ratio.to_string(index=False))


if __name__ == "__main__":
    main()
