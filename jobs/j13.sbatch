#!/bin/bash
#SBATCH --job-name=eoup_j13_heads
#SBATCH --account=hai_1367
#SBATCH --partition=dc-hwai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#
# J13 (Part 2b A): rerun of the two J10 head trainings that failed.
#   sbatch jobs/j13.sbatch

set -euo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"
export OMP_NUM_THREADS=4
LOG="logs/j13_${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/gpu_queue.py jobs/j13/phase_1.txt --gpus 4 --log-dir "$LOG"
for f in "$LOG"/*.log; do echo "== $f"; grep -E "it_per_s|done|Error|error" "$f" | tail -4 || true; done
echo "=== done $(date +%T)"
