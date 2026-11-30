#!/bin/bash
#SBATCH --job-name=eoup_j16_test
#SBATCH --account=hai_1367
#SBATCH --partition=dc-hwai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64            # max: 64 physical cores (128 threads)
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#
# J16 (Part 2b test, D44/D46): TerraMind-base test for the frozen C_base (step 2.8) with all baselines and
# references; C_base on GEO-Bench (validation, then test); package A+B test on TerraMind-tiny.
# Phase 1 caches and scores; phase 2 retrains the base raw-band conv heads on test (D38).
#   sbatch jobs/j16.sbatch

set -euo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"
export OMP_NUM_THREADS=4
LOG="logs/j16_${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv
for phase in 1 2; do
  echo "=== phase $phase $(date +%T)"
  python scripts/gpu_queue.py jobs/j16/phase_$phase.txt --gpus 4 --log-dir "$LOG/phase_$phase" || echo "=== phase $phase: some commands FAILED (see $LOG/phase_$phase)"
done
echo "=== done $(date +%T)"
