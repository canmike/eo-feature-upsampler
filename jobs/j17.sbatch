#!/bin/bash
#SBATCH --job-name=eoup_j17_smoke
#SBATCH --account=hai_1367
#SBATCH --partition=dc-hwai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
#
# J17 (docs/PART2C_PLAN.md): smoke test of Part 2c on TerraMind-base: E1 literature training throughput, E0 cache
# rebuild by hard links, E5 no-upsampling heads, step 2.12(b) decoder arms (2 epochs) and their scoring.
#   sbatch jobs/j17.sbatch

set -euo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"
export OMP_NUM_THREADS=4
export EOUP_ENCODER=base
LOG="logs/j17_${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/gpu_queue.py jobs/j17/phase_1.txt --gpus 4 --log-dir "$LOG" || echo "=== some commands FAILED (see $LOG)"
for f in "$LOG"/*.log; do echo "== $f"; grep -E "it_per_s|LAYER|mIoU=|RMSE=|done|Error|error" "$f" | tail -5; done
echo "=== done $(date +%T)"
