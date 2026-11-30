#!/bin/bash
#SBATCH --job-name=eoup_j11_smoke_base
#SBATCH --account=hai_1367
#SBATCH --partition=dc-hwai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x_%j.out
#
# J11 (docs/PART2B_PLAN.md, package C): smoke test of TerraMind-base training and caching; run from the part2b-base worktree.
#   sbatch jobs/j11.sbatch

set -euo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"
export OMP_NUM_THREADS=4
export EOUP_ENCODER=base
LOG="logs/j11_${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/gpu_queue.py jobs/j11/phase_1.txt --gpus 4 --log-dir "$LOG"
for f in "$LOG"/*.log; do echo "== $f"; grep -E "it_per_s|done|Error|error" "$f" | tail -4; done
echo "=== done $(date +%T)"
