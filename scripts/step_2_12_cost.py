"""Step 2.12 cost metrics (G2 condition 5): inference time and peak memory per batch of 224x224
windows, for frozen TerraMind-tiny + UPerNet (PANGAEA, built from a trained run's config) and
frozen TerraMind-tiny + our upsampler + the small conv head. Weights do not affect cost, so the
conv head is freshly initialized. bf16 autocast, batch 8, 20 warm-up and 100 timed batches.

    python scripts/step_2_12_cost.py --task sen1floods11 --subset S1+S2 --run A
"""

from __future__ import annotations

import argparse
import logging
import time

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from eoup.data.tasks import TASKS
from eoup.encoders.terramind import TerraMindEncoder
from eoup.eval.heads import GroupedConvHeads
from eoup.eval.records import RunRecord
from eoup.paths import CHECKPOINT_ROOT
from eoup.upsamplers.model import GUIDANCE_CHANNELS, load_upsampler

BATCH, WARMUP, TIMED, SIZE = 8, 20, 100, 224


def measure(fn) -> dict[str, float]:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(WARMUP):
            fn()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(TIMED):
            fn()
        torch.cuda.synchronize()
    return {"ms_per_window": (time.time() - t0) / (TIMED * BATCH) * 1e3,
            "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True)
    p.add_argument("--subset", required=True)
    p.add_argument("--run", default="A")
    args = p.parse_args()
    spec = TASKS[args.task]
    key = args.subset.replace("+", "")
    run_dir = CHECKPOINT_ROOT / "pangaea" / f"step_1_14_terramind_tiny_upernet_{args.task}_{key}_s0"
    cfg = OmegaConf.load(next(run_dir.glob("*/configs/config.yaml")))
    encoder = instantiate(cfg.encoder)
    encoder.load_encoder_weights(logging.getLogger("cost"))
    upernet = instantiate(cfg.decoder, encoder=encoder).cuda().eval()
    img = {}
    if "S2" in args.subset:
        img["optical"] = torch.rand(BATCH, len(spec.s2_bands), 1, SIZE, SIZE, device="cuda") * 3000 / spec.s2_scale
    if "S1" in args.subset:
        img["sar"] = -25 + 20 * torch.rand(BATCH, 2, 1, SIZE, SIZE, device="cuda")
    results = {"upernet": measure(lambda: upernet(img, output_shape=(SIZE, SIZE)))}
    results["upernet"]["trainable_params_m"] = sum(p.numel() for n, p in upernet.named_parameters()
                                                   if not n.startswith("encoder.")) / 1e6
    del upernet, encoder
    torch.cuda.empty_cache()

    tm = TerraMindEncoder("tiny", modalities=tuple(m for m in (spec.s2_modality, spec.s1_modality) if m)).cuda()
    model = load_upsampler(args.run).cuda()
    head = GroupedConvHeads([0], tm.embed_dim, spec.num_classes if spec.kind == "segmentation" else 1).cuda().eval()
    inputs = {}
    if "S2" in args.subset:
        inputs[spec.s2_modality] = (img["optical"][:, :, 0] * spec.s2_scale, spec.s2_bands)
    if "S1" in args.subset:
        inputs[spec.s1_modality] = (img["sar"][:, :, 0], ("VV", "VH"))
    guidance = torch.randn(BATCH, GUIDANCE_CHANNELS, SIZE, SIZE, device="cuda")

    def ours():
        return head.shared(model(guidance, tm(inputs)[0], (SIZE, SIZE)))
    results["ours_conv"] = measure(ours)
    results["ours_conv"]["trainable_params_m"] = (sum(p.numel() for p in model.parameters())
                                                  + sum(p.numel() for p in head.parameters())) / 1e6
    record = RunRecord(run_id=f"step_2_12_cost_{args.task}_{key}", step="2.12", method="cost", encoder="terramind_tiny",
                       config={"batch": BATCH, "size": SIZE, "precision": "bf16", "run": args.run})
    for name, r in results.items():
        record.add_metrics(args.task, "n/a", args.subset, {f"{name}_{k}": v for k, v in r.items()})
        print(name, {k: round(v, 3) for k, v in r.items()}, flush=True)
    record.finish()


if __name__ == "__main__":
    main()
