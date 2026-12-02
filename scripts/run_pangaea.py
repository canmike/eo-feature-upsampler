"""Train one PANGAEA decoder on a frozen encoder and record the validation score (1.1, 1.14),
or score a trained one on the test split (2.9, after G1; ``--eval-test``).

Builds the Hydra overrides for a task from our registry, runs PANGAEA's run.py (patched:
the final evaluation uses the best checkpoint on the validation split, D9), parses the score
from its log and writes the run record.

    python scripts/run_pangaea.py --step 1.1 --task sen1floods11 --encoder terramind_base \
        --decoder upernet --subset S1+S2 --seed 0
    python scripts/run_pangaea.py --step 2.9 --eval-test --trained-step 1.14 --task mados \
        --encoder terramind_tiny --decoder upernet --subset S2
    python scripts/run_pangaea.py --step 2.12 --task mados --encoder terramind_base --decoder upernet_ours --seed 1

Decoders ``upernet_raw`` and ``upernet_ours`` are plan step 2.12(b) (``eoup.eval.pangaea_fusion``).
"""

from __future__ import annotations

import argparse
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

import yaml

from eoup.data.tasks import TASKS, pangaea_dataset_config, pangaea_dataset_name
from eoup.eval.pangaea_runs import best_experiment, run_dir, run_name
from eoup.eval.records import RunRecord
from eoup.paths import DATA_ROOT, PANGAEA_ROOT, PROJECT_ROOT

DECODERS = ["upernet", "upernet_raw", "upernet_ours", "unet"]   # upernet_*: step 2.12(b), eoup.eval.pangaea_fusion



def overrides(task: str, encoder: str, decoder: str, subset: str, seed: int, epochs: int,
              precision: str, work_dir: Path) -> list[str]:
    spec = TASKS[task]
    seg = spec.kind == "segmentation"
    ov = [
        f"task={'segmentation' if seg else 'regression'}",
        f"dataset={pangaea_dataset_name(task)}",
        f"dataset.root_path={DATA_ROOT / task}",
        f"decoder={'seg' if seg else 'reg'}_{decoder}",
        f"criterion={'cross_entropy' if seg else 'mse'}",
        f"task.trainer.n_epochs={epochs}",
        f"task.trainer.precision={precision}",
        f"seed={seed}",
        f"work_dir={work_dir}",
        "use_wandb=false",
        f"hydra.searchpath=[file://{PROJECT_ROOT / 'configs' / 'pangaea'}]",
    ]
    if task == "ai4smallfarms":  # D19: 2-class softmax (num_classes=1 + CE gives zero loss)
        ov.append("dataset.num_classes=2")
    if task == "biomassters":  # single date (PANGAEA's temp=6, i.e. March)
        ov.append("dataset.multi_temporal=1")
    if encoder.startswith("terramind"):
        data_bands = yaml.safe_load(pangaea_dataset_config(task).read_text())["bands"]
        bands = {}
        if "S2" in subset:
            bands["optical"] = list(spec.s2_bands)
        if "S1" in subset:
            bands["sar"] = [data_bands["sar"][i] for i in spec.s1_channels]
        if spec.window != 224:  # PASTIS runs at its native 128 px (D53)
            ov.append(f"encoder.input_size={spec.window}")
        ov += [f"encoder={encoder}", f"encoder.task={task}", f"encoder.subset={subset}",
               f"preprocessing={'seg' if seg else 'reg'}_wo_norm",
               "encoder.input_bands={" + ",".join(f"{k}:[{','.join(v)}]" for k, v in bands.items()) + "}"]
    elif encoder == "unet":  # trained from scratch on all raw bands, PANGAEA's defaults
        ov += ["encoder=unet_encoder", f"preprocessing={'seg' if seg else 'reg'}_default", "finetune=true"]
    else:
        raise ValueError(encoder)
    return ov


def parse_score(log: str, seg: bool) -> dict[str, float]:
    """Score of the final (best-checkpoint) evaluation, i.e. the last block in the log."""
    if seg:
        blocks = re.findall(r"------- IoU --------\n(.*?)\[\w+\] Mean\s+([\d.]+)", log, re.S)
        per_class = re.findall(r"^(.+?)\t\s*([\d.]+)$", blocks[-1][0], re.M)
        out = {"mIoU": float(blocks[-1][1])}
        out |= {f"IoU_{i}": float(v) for i, (_, v) in enumerate(per_class)}
        return out
    rmse = re.findall(r"RMSE \t\s*([\d.]+)", log)
    return {"RMSE": float(rmse[-1])}


def run_pangaea(ov: list[str]) -> None:
    with socket.socket() as s:  # free port for torchrun's rendezvous (several runs per node)
        s.bind(("", 0))
        port = s.getsockname()[1]
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nnodes=1", "--nproc_per_node=1",
           f"--master_port={port}", str(PANGAEA_ROOT / "pangaea" / "run.py"), "--config-name=train", *ov]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=PANGAEA_ROOT, env=os.environ.copy())


def evaluate_test(args, run_id: str, trained_dir: Path) -> None:
    """Best checkpoint of a trained run (selected on validation) scored once on test."""
    exp_dir = best_experiment(trained_dir)   # the completed run whose validation score was recorded
    record = RunRecord(run_id=run_id, step=args.step, method=f"{args.decoder}_frozen" if args.encoder != "unet" else "unet_scratch",
                       encoder=args.encoder, seed=args.seed, config={"args": vars(args), "checkpoint_dir": str(exp_dir)})
    # Hydra still needs the training config groups to compose; run.py then reloads the saved config.
    ov = overrides(args.task, args.encoder, args.decoder, args.subset, args.seed, args.epochs, args.precision,
                   trained_dir)
    run_pangaea(ov + [f"num_workers={args.num_workers}", f"test_num_workers={args.num_workers}", "train=false",
                      f"ckpt_dir={exp_dir}", "+final_eval_split=test", "+allow_test=true"])
    log = max(exp_dir.glob("test.log*"), key=lambda f: f.stat().st_mtime).read_text()
    metrics = parse_score(log, TASKS[args.task].kind == "segmentation")
    print(run_id, metrics, flush=True)
    record.add_metrics(args.task, "test", args.subset, metrics)
    record.finish()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--step", required=True)
    p.add_argument("--task", required=True, choices=list(TASKS))
    p.add_argument("--encoder", required=True, choices=["terramind_tiny", "terramind_base", "unet"])
    p.add_argument("--decoder", default="upernet", choices=DECODERS)
    p.add_argument("--subset", default="S2")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--precision", default="bfp16", choices=["fp32", "fp16", "bfp16"])  # PANGAEA spelling
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--extra", nargs="*", default=[], help="raw Hydra overrides (smoke tests)")
    p.add_argument("--eval-test", action="store_true", help="score the run trained at --trained-step on test")
    p.add_argument("--trained-step", help="step of the trained run to score (with --eval-test)")
    args = p.parse_args()

    names = (args.encoder, args.decoder, args.task, args.subset, args.seed)
    run_id = run_name(args.step, *names)
    if args.eval_test:
        evaluate_test(args, run_id, run_dir(args.trained_step, *names))
        return
    work_dir = run_dir(args.step, *names)
    work_dir.mkdir(parents=True, exist_ok=True)
    ov = overrides(args.task, args.encoder, args.decoder, args.subset, args.seed, args.epochs,
                   args.precision, work_dir)
    ov += [f"num_workers={args.num_workers}", f"test_num_workers={args.num_workers}", *args.extra]
    record = RunRecord(run_id=run_id, step=args.step, method=f"{args.decoder}_frozen" if args.encoder != "unet" else "unet_scratch",
                       encoder=args.encoder, seed=args.seed, config={"args": vars(args), "overrides": ov})
    run_pangaea(ov)

    log = max(work_dir.glob("*/train.log*"), key=lambda f: f.stat().st_mtime).read_text()
    metrics = parse_score(log, TASKS[args.task].kind == "segmentation")
    print(run_id, metrics, flush=True)
    record.add_metrics(args.task, "val", args.subset, metrics)
    record.finish()
    for ckpt in work_dir.glob("*/checkpoint_*.pth"):  # keep only the best checkpoint
        if not ckpt.name.endswith("_best.pth"):
            ckpt.unlink()


if __name__ == "__main__":
    main()
