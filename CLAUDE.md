# CLAUDE.md: eo-feature-upsampler

## What this project is

A modality-aware feature upsampler for frozen Earth-observation encoders (TerraMind first, then
other encoders). It takes a coarse patch feature map and the S1/S2 input, and returns one feature
vector per pixel. The goal is a conference paper.

**[docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md) is the single source of truth** for steps, gates,
baselines, metrics and statistics. Read the relevant step before you work on it. If code and plan
disagree, the plan wins, unless [docs/decisions.md](docs/decisions.md) records a change.

## Roles and how we work

- The user is the **PI**. They approve gates, every value the plan marks "proposed", and any
  change to the plan. Claude is the **research engineer**. Claude implements, downloads, runs,
  submits jobs, takes engineering decisions, and reports back.
- **MVP first.** Build the smallest thing that answers the step's question. Generalize only when
  a result needs it. Get a number before you build a framework.
- **Gates (G0–G3).** At each gate, write `docs/gates/G<n>.md` (results, decisions, surprises),
  report to the PI, and **stop until the PI approves**.
- **Test splits.** Never score a test split before G2 (Part 2) or G3 (Part 3). Every choice is
  made on validation. Data loaders refuse `split=test` unless an explicit flag is passed.
- **Deviations from the plan** (missing data, code that does not run, a result that contradicts
  an assumption): add a dated entry to `docs/decisions.md` (date, step, decision, reason, approved
  by). Take the closest option that keeps the step's purpose, and flag it in the next report.
- **Report faithfully.** Report failed jobs, skipped steps, odd numbers and bugs found in earlier
  results, even if they invalidate earlier work.

### Reporting to the PI

After each step or batch of jobs, report:

- what ran;
- the key numbers, in a table, with 95% bootstrap intervals once three seeds exist;
- the cost in GPU-hours and core-hours;
- what the result means for the plan;
- what comes next;
- any decision the PI must make.

Keep it short.

## Compute: JURECA-DC at JSC

- Use account `hai_1367` and partition `dc-hwai`. This is the only partition the account has;
  there is no devel partition. Each node has 4× H100, 128 CPUs and 512 GB RAM.
- **dc-hwai allocates whole nodes.** A 1-GPU job is billed as 4 GPUs. Billing is 64 core-h per
  node-hour (checked against `sacct`).
- **The compute budget is the binding constraint.** On 2026-11-23, 5,904 of 80,000 core-h were
  left (about 92 node-hours, or about 370 H100-hours). The period ends 2027-06-30, and other
  project members draw on the same budget. Before submitting anything over 2 node-hours, run
  `jutil project cpuquota -p hai_1367` and put the core-h estimate in the report.
- **Spending caps set by the PI.** Setup plus Part 1 together: **under 15 GPU-hours**. Count
  billed GPUs: whole nodes, so 15 GPU-hours = 3.75 node-hours = 240 core-h. Before each job,
  estimate its share of the cap. In every report, give the total spent against the cap; take
  actual spend from `sacct`.
- **Use all 4 GPUs of every node.** Use DDP, or pack 4 independent runs into one job (one per
  GPU: `CUDA_VISIBLE_DEVICES=$i python ... &`, then `wait`). Group many short runs, such as head
  trainings or seeds, into one job.
- For single-node DDP, use one SLURM task and let torchrun or Lightning spawn the workers. Do not
  use `srun` on a single node.
- Always set `--time` explicitly; the partition default is 30 min. Ask for a realistic limit:
  short jobs backfill sooner, and queue waits of several hours are normal.
- **Cache what is frozen.** The encoder's 14×14 patch features are cheap to store. Compute
  upsampled 224×224 features on the fly. A linear head on bilinear features equals bilinear
  upsampling of per-patch logits (plan step 1.4); use this.
- **Login nodes** are for editing, downloads, git and small CPU checks only. No training and no
  GPU work.
- **Compute nodes:** assume there is no internet. Download datasets, weights and Hugging Face
  models on the login node first, and set `HF_HUB_OFFLINE=1` in jobs.

## Jobs and monitoring

- Each job is a sbatch script in `jobs/` that starts with `source jobs/env.sh`. Logs go to
  `logs/%x_%j.out`. The header always includes `--account=hai_1367 --partition=dc-hwai`.
- **Every submitted job gets a background checker.** Use Monitor, or a background loop that
  polls `sacct -j <id>` until the job reaches COMPLETED, FAILED, TIMEOUT, OUT_OF_MEMORY or
  CANCELLED. When it ends, read the log tail, check that the expected outputs exist, and report.
  If it failed, diagnose the cause before resubmitting; never blind-resubmit.
- Run a smoke test before every long job: a few iterations, on one node, with a short `--time`.
- Use `sbatch --test-only` to estimate the start time when it matters.

## Storage

Everything lives in the repo: `/p/project1/hai_1367/hucko2/eo-feature-upsampler`.

| What | Where | In git? |
| --- | --- | --- |
| Code, configs, docs, results CSVs | `src/`, `configs/`, `docs/`, `results/`, … | yes |
| Datasets (PANGAEA, TerraMesh subset) | `data/` | no (gitignored) |
| Pretrained weights (encoders, released upsamplers) | `weights/` | no |
| Feature caches | `cache/` | no |
| Our trained checkpoints | `checkpoints/` | no |
| SLURM logs | `logs/` | no |
| External repos | `third_party/` | no |
| Hugging Face cache | `HF_HOME=/p/project1/hai_1367/hucko2/.cache/huggingface` (set in `~/.bashrc`) | no |

Code refers to these folders by paths relative to the repo root (`PROJECT_ROOT`, set by
`jobs/env.sh`), never by absolute paths.

- **Do not use scratch.** On 2026-11-23, `/p/scratch/hai_1367` was over its inode soft limit
  (4.24M used; soft limit 4.0M, hard limit 4.4M). JSC also purges scratch files that are not
  accessed for 90 days.
- On 2026-11-23, project1 had 2.9 of 16 TB and 1.3M of 3.0M inodes in use, shared by the whole
  group. **Keep file counts low.** Keep TerraMesh in its original shards and never extract it to
  loose tiles. Write caches as a few large files (npy, zarr or h5), not one file per chip.

## Environment

The venv is created during setup. If setup differs from what is written here, update this
section.

- Use a uv venv at `.venv` with Python 3.11 managed by uv. The uv build is standalone and does
  not need JSC modules. A venv built on the module Python breaks when that module is not loaded:
  `../terraverse/.venv` fails with a missing `libpython3.13.so`. Install PyTorch from PyPI CUDA
  wheels.
- **Before running anything** (pytest, a script, or a job), run `source jobs/env.sh`. It
  activates `.venv` and sets `PROJECT_ROOT`, the HF and torch caches, and `PYTHONPATH`.
- `UV_CACHE_DIR` and `UV_PYTHON_INSTALL_DIR` are set in `~/.bashrc`. The uv binary was not on
  `PATH` on 2026-11-23; install it into `~/.local/bin` if it is missing.
- **External code** (PANGAEA, TerraTorch, AnyUp, NAF, FeatUp, JAFAR, UPLiFT, …) is cloned into
  `third_party/` (gitignored). Record each repo's pinned commit in `third_party/COMMITS.md`.
  Wrap external code from `src/` rather than editing it. If a patch is unavoidable, keep it as
  a `.patch` file in `patches/`.

## Repository layout

```
configs/           one YAML file per run
src/upsampler/     our model, objectives A and B
src/baselines/     classical filters, raw-band concat, wrappers for literature upsamplers
src/eval/          PANGAEA integration, task heads, metrics, bootstrap
scripts/           one entry point per plan step, e.g. step_1_5_magnification.py
jobs/              sbatch scripts + env.sh
tests/             pytest
results/           CSV files (results/runs/, results/per_chip/)
docs/decisions.md  decision log
docs/gates/        one report per gate
data/ weights/ cache/ checkpoints/ logs/ third_party/   gitignored, see Storage
```

## Records (required by the plan)

- **Every run writes `results/runs/<run_id>.json`** containing the config, git commit, seed,
  checkpoint sha256, start and end time, GPU type and count, peak memory and wall time.
- **Results CSV:** one row per run, task, modality subset, seed and metric. Columns: `run_id,
  step, method, encoder, task, split, modality_subset, seed, metric, value`.
- **Per-chip scores** go in `results/per_chip/<run_id>.csv`. The bootstrap needs them, so never
  skip them.
- **Commit before launching** any run whose numbers might be reported, so that the run's
  recorded commit is the code that ran. If the tree is dirty, save the `git diff` next to the
  run record.

## Conventions

- **Write clean code.** This repo is Claude's workspace, and the code ships with the paper.
  Write small, readable modules; don't copy-paste between scripts; delete dead code and
  one-off hacks once a step is done.
- Write type hints and short docstrings. Use pytest for anything that touches numbers: metrics,
  bootstrap, label downsampling, modality masks, the output shapes of the upsampler.
- Fix every seed and log it. bf16 or TF32 is fine for frozen-encoder inference; compute metrics
  in fp32.
- Never resize inputs silently. Log every resize (plan step 1.1).
- Save every figure as a 150 DPI PNG next to the CSV it is drawn from.
- Git: commit to `main` after each logical change, with a descriptive message. Create a branch
  only when it is really needed, for example for a risky change that may be thrown away. Do not
  push without the PI's OK. Never commit data, weights or checkpoints.

## Gotchas

Append non-obvious lessons here as they come up: things that cost time, or that silently
corrupt results.
