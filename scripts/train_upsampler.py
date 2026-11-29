"""Part 2 training (steps 2.3-2.6): one upsampler run for frozen TerraMind
(tiny; base with EOUP_ENCODER=base, Part 2b package C).

    python scripts/train_upsampler.py configs/part2/B.yaml [--steps N] [--limit 64]
                                      [--time-limit-min M] [--run-id NAME] [--step 2.3]

``--limit 64`` is the step 2.3 overfit test (train on the first 64 tiles of the manifest).
Logs: results/train_logs/<run_id>.csv (losses, throughput, held-out loss, output/TerraMind
norm ratio). Checkpoints: checkpoints/part2/<run_id>/last.pt (+ every ckpt_every steps).
"""

from __future__ import annotations

import argparse
import csv
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from eoup.data.terramesh import read_samples
from eoup.data.terramesh_train import TerraMeshTiles
from eoup.data.terramesh_train import SUBSETS
from eoup.encoders.terramind import ENCODER, ENCODER_NAME, TerraMindEncoder
from eoup.eval.records import RunRecord, sha256
from eoup.paths import CHECKPOINT_ROOT, RESULTS_ROOT, WEIGHTS_ROOT
from eoup.upsamplers.model import EOUpsampler
from eoup.upsamplers.objectives import OBJECTIVES, Batch, encode, guidance, sample_band_set
from eoup.upsamplers.objectives import S2_BANDS, WINDOW, crop

ANYUP_WEIGHTS = WEIGHTS_ROOT / "torch" / "hub" / "checkpoints" / "anyup_multi_backbone.pth"
N_HELDOUT = 64


def heldout_batches(allowed: tuple[int, ...], batch: int) -> list[dict[str, torch.Tensor]]:
    """64 TerraMesh validation tiles (not used for training), the allowed subsets assigned in turn."""
    samples = read_samples(["S2L2A", "S1GRD"], limit=N_HELDOUT)
    subsets = [allowed[i % len(allowed)] for i in range(len(samples))]
    out = []
    for i in range(0, len(samples), batch):
        chunk = samples[i:i + batch]
        out.append({"s2": torch.from_numpy(np.stack([s.bands["S2L2A"] for s in chunk])),
                    "s1": torch.from_numpy(np.stack([s.bands["S1GRD"] for s in chunk])),
                    "s2_ok": torch.from_numpy(np.stack([~np.isin(s.cloud_mask, (3, 4, 5, 6)) for s in chunk])),
                    "subset": torch.tensor(subsets[i:i + batch])})
    return out


@torch.no_grad()
def evaluate(model, tm, objective, batches, device) -> dict[str, float]:
    """Held-out objective loss (fixed random offsets) and the output/TerraMind norm ratio."""
    model.eval()
    gen = torch.Generator().manual_seed(1234)
    losses, ratios = [], []
    for raw in batches:
        b = Batch(raw, S2_BANDS, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses.append(float(objective(model, tm, b, gen)["main"]))
            z = torch.zeros(len(b), dtype=torch.long)
            s2, s1, ok = (crop(t, z, z, WINDOW) for t in (b.s2, b.s1, b.s2_ok))
            f = encode(tm, b, s2, s1)
            out = model(guidance(model, b, s2, s1, ok), f, (WINDOW, WINDOW))
        ratios.append(float(out.float().norm(dim=1).mean() / f.float().norm(dim=1).mean()))
    model.train()
    return {"heldout_loss": float(np.mean(losses)), "norm_ratio": float(np.mean(ratios))}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    p.add_argument("--steps", type=int)
    p.add_argument("--limit", type=int, help="train on the first N manifest tiles (step 2.3)")
    p.add_argument("--time-limit-min", type=float)
    p.add_argument("--run-id")
    p.add_argument("--step", help="plan step recorded for this run (default: the config's)")
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config))
    for key in ("steps", "limit", "time_limit_min", "run_id", "step"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    run_id = cfg["run_id"]
    device = torch.device("cuda")
    torch.manual_seed(cfg["seed"])
    gen = torch.Generator().manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True

    cfg["encoder"] = ENCODER
    tm = TerraMindEncoder(ENCODER, modalities=("S2L2A", "S1GRD")).to(device)
    model = EOUpsampler(cfg["variant"])
    if cfg["init"] == "anyup_multi":
        model.init_from_anyup(torch.load(ANYUP_WEIGHTS, map_location="cpu"))
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], betas=(0.9, 0.999))
    objective = OBJECTIVES[cfg["objective"]]
    need_s2 = cfg["variant"] == "V3"
    only = tuple(SUBSETS.index(s) for s in cfg["subsets"]) if cfg.get("subsets") else None
    data = TerraMeshTiles(seed=cfg["seed"], need_s2=need_s2, limit=cfg.get("limit"), subsets=only)
    loader = DataLoader(data, batch_size=cfg["batch_size"], num_workers=cfg["num_workers"], pin_memory=True,
                        persistent_workers=True, prefetch_factor=4)
    heldout = heldout_batches(only or ((1, 2) if need_s2 else (0, 1, 2)), 8)
    ckpt_dir = CHECKPOINT_ROOT / "part2" / run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS_ROOT / "train_logs" / f"{run_id}.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = RunRecord(run_id=run_id, step=cfg["step"], method=f"ours_{run_id}", encoder=ENCODER_NAME,
                       config=cfg, seed=cfg["seed"])

    def save(step: int, name: str) -> None:
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step, "cfg": cfg,
                    "variant": cfg["variant"]}, ckpt_dir / name)

    fields = ["step", "elapsed_s", "it_per_s", "total", "main", "down", "aug", "heldout_loss", "norm_ratio"]
    t0 = t_last = time.time()
    recent: list[float] = []
    with open(log_path, "w", newline="") as fh:
        log = csv.DictWriter(fh, fieldnames=fields)
        log.writeheader()
        step = 0
        for raw in loader:
            b = Batch(raw, sample_band_set(gen, cfg["band_p_all"]), device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                losses = objective(model, tm, b, gen)
            opt.zero_grad(set_to_none=True)
            losses["total"].backward()
            opt.step()
            step += 1
            recent.append(float(losses["main"]))
            done = step >= cfg["steps"] or (cfg.get("time_limit_min") and time.time() - t0 > 60 * cfg["time_limit_min"])
            if step % cfg["log_every"] == 0 or done:
                row = {"step": step, "elapsed_s": round(time.time() - t0, 1),
                       "it_per_s": round(cfg["log_every"] / (time.time() - t_last), 2)}
                row |= {k: round(float(v), 5) for k, v in losses.items()}
                if step % cfg["val_every"] == 0 or done:
                    row |= {k: round(v, 5) for k, v in evaluate(model, tm, objective, heldout, device).items()}
                log.writerow(row)
                fh.flush()
                print(row, flush=True)
                t_last = time.time()
            if step % cfg["ckpt_every"] == 0:
                save(step, f"step_{step:06d}.pt")
            if done:
                break
    save(step, "last.pt")
    final = evaluate(model, tm, objective, heldout, device)
    record.checksums["last.pt"] = sha256(ckpt_dir / "last.pt")
    record.add_metrics("terramesh", "val", "mixed", {"steps": step, "train_main_last100": float(np.mean(recent[-100:])),
                                                     "it_per_s": step / (time.time() - t0), **final})
    record.finish()
    print("done", run_id, step, final, flush=True)


if __name__ == "__main__":
    main()
