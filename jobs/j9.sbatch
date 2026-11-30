#!/bin/bash
#SBATCH --job-name=eoup_j9_smoke
#SBATCH --account=hai_1367
#SBATCH --partition=dc-hwai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#
# J9 (docs/PART2B_PLAN.md, package A): smoke test of the trained literature upsamplers (D41).
#   sbatch jobs/j9.sbatch

set -euo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"
export OMP_NUM_THREADS=4
LOG="logs/j9_${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/gpu_queue.py jobs/j9/phase_1.txt --gpus 4 --log-dir "$LOG"
for f in "$LOG"/*.log; do echo "== $f"; grep -E "it_per_s|done|Error|error" "$f" | tail -4 || true; done
echo "=== done $(date +%T)"
