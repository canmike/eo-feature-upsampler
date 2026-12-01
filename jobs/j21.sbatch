#!/bin/bash
#SBATCH --job-name=eoup_j21_val
#SBATCH --account=hai_1367
#SBATCH --partition=dc-hwai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x_%j.out
#
# J21 (docs/PART2D_PLAN.md, D52-D55): Part 2d validation on TerraMind-base for the four GEO-Bench-2 datasets: caches,
# Upsample Anything fits, every linear-head method (3 seeds), raw bands + conv head (saved), no upsampling, ours and the
# guidance control, patch-label ceilings, UPerNet plain and + ours (seed 0) scored with our scorer. Then the gate report.
#   sbatch jobs/j21.sbatch

set -euo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"
export OMP_NUM_THREADS=4
LOG="logs/j21_${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv
for phase in 1 2; do
  echo "=== phase $phase $(date +%T)"
  python scripts/gpu_queue.py jobs/j21/phase_$phase.txt --gpus 4 --log-dir "$LOG/phase_$phase" || echo "=== phase $phase: some commands FAILED (see $LOG/phase_$phase)"
done
echo "=== done $(date +%T)"
