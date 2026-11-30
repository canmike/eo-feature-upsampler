"""Plan step 2.7 (Part 2b package A, D41; Part 2c E1, D48): train a literature upsampler for frozen
TerraMind (tiny or base) with its authors' objective, loss, optimizer and defaults (``eoup.baselines.trained``).

    python scripts/train_literature.py --method jafar [--encoder base] [--steps N] [--time-limit-min M]

Compute cap: the method's default number of steps, stopped at our upsampler's training wall time on
the same encoder (tiny run A: 167 min; base C_base: 200 min; one H100, four runs per node). Data: the step 2.1 TerraMesh tiles with S2 or
S1+S2 TerraMind input and the D34 S2 band sets, as for our runs.
Logs: results/train_logs/<run_id>.csv. Checkpoints: checkpoints/part2b/<run_id>/last.pt (run id = method, + _base for TerraMind-base).
"""

from __future__ import annotations

import argparse
import csv
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from eoup.baselines.trained import CHECKPOINTS, METHODS, build
from eoup.data.terramesh_train import TerraMeshTiles
from eoup.encoders.terramind import ENCODER, TerraMindEncoder
from eoup.eval.records import RunRecord, sha256
from eoup.paths import RESULTS_ROOT
from eoup.upsamplers.objectives import Batch, sample_band_set

# Compute cap = our upsampler's training time on the same encoder (D41, D48)
TIME_CAP_MINUTES = {"tiny": 167,   # results/runs/A.json: 10,027 s
                    "base": 200}   # results/runs/C_base.json: 12,019 s
BAND_P_ALL = 0.5             # as our runs (D34)


@torch.no_grad()
def sanity(model, tm, b: Batch) -> dict[str, float]:
    """Output/bilinear feature-norm ratio and finiteness on 4 tiles of one batch (224 windows; the
    whole batch at 224 px does not fit for UPLiFT with 768-d TerraMind-base features)."""
    from eoup.baselines.trained.base import random_window
    from eoup.upsamplers.objectives import encode
    from eoup.upsamplers.released import bilinear
    model.eval()
    s2, s1, img = random_window(b, 224, torch.Generator().manual_seed(0))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        f = encode(tm, b, s2, s1).float()[:4]
    out = model(img[:4], f)
    model.train()
    ratio = out.norm(dim=1).mean() / bilinear(f, (224, 224)).norm(dim=1).mean()
    return {"norm_ratio": float(ratio), "finite": float(torch.isfinite(out).all())}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", required=True, choices=list(METHODS))
    p.add_argument("--steps", type=int, help="default: the method's own")
    p.add_argument("--time-limit-min", type=float, help="default: our upsampler's training time on --encoder")
    p.add_argument("--run-id")
    p.add_argument("--encoder", default=ENCODER, choices=["tiny", "base"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=14)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--ckpt-every", type=int, default=10_000)
    args = p.parse_args()
    run_id = args.run_id or args.method + ("" if args.encoder == "tiny" else f"_{args.encoder}")
    args.time_limit_min = args.time_limit_min or TIME_CAP_MINUTES[args.encoder]
    device = torch.device("cuda")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    tm = TerraMindEncoder(args.encoder, modalities=("S2L2A", "S1GRD")).to(device)
    model = build(args.method, tm.embed_dim, train=True).to(device).train()
    steps = args.steps or model.default_steps
    opt = model.make_optimizer()
    data = TerraMeshTiles(seed=args.seed, need_s2=True)
    loader = DataLoader(data, batch_size=model.batch_size, num_workers=args.num_workers, pin_memory=True,
                        persistent_workers=True, prefetch_factor=4)
    cfg = {"method": args.method, "encoder": args.encoder, "steps": steps, "default_steps": model.default_steps,
           "time_limit_min": args.time_limit_min, "batch_size": model.batch_size, "band_p_all": BAND_P_ALL,
           "seed": args.seed}
    record = RunRecord(run_id=run_id, step="2.7", method=args.method, encoder=f"terramind_{args.encoder}",
                       config=cfg, seed=args.seed)
    ckpt_dir = CHECKPOINTS / run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS_ROOT / "train_logs" / f"{run_id}.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def save(step: int, name: str) -> None:
        torch.save({"method": args.method, "dim": tm.embed_dim, "model": model.state_dict(), "step": step,
                    "cfg": cfg}, ckpt_dir / name)

    t0 = t_last = time.time()
    recent: list[float] = []
    step, writer, b = 0, None, None
    with open(log_path, "w", newline="") as fh:
        for raw in loader:
            b = Batch(raw, sample_band_set(gen, BAND_P_ALL), device)
            losses = model.train_step(tm, b, gen)
            model.before_optimizer_step(step)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            recent.append(losses["loss"])
            done = step >= steps or time.time() - t0 > 60 * args.time_limit_min
            if step % args.log_every == 0 or done:
                row = {"step": step, "elapsed_s": round(time.time() - t0, 1),
                       "it_per_s": round(args.log_every / (time.time() - t_last), 2),
                       **{k: round(v, 5) for k, v in losses.items()}}
                if writer is None:
                    writer = csv.DictWriter(fh, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                fh.flush()
                print(row, flush=True)
                t_last = time.time()
            if step % args.ckpt_every == 0:
                save(step, f"step_{step:06d}.pt")
            if done:
                break
    save(step, "last.pt")
    final = sanity(model, tm, b)
    record.checksums["last.pt"] = sha256(ckpt_dir / "last.pt")
    record.add_metrics("terramesh", "train", "mixed", {"steps": step, "train_loss_last100": float(np.mean(recent[-100:])),
                                                       "it_per_s": step / (time.time() - t0), **final})
    record.finish()
    print("done", run_id, step, final, flush=True)


if __name__ == "__main__":
    main()
