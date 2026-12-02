#!/bin/bash
#SBATCH --job-name=eoup_j22a_test
#SBATCH --account=hai_1367
#SBATCH --partition=dc-hwai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#
# J22a (docs/PART2D_PLAN.md, D52-D56): Part 2d test, scored once with the validation choices (D38): CloudSEN12, Kuro Siwo, PASTIS UPerNet runs.
# Runs alongside J22b (two nodes, PI 2026-12-02).
#   sbatch jobs/j22a.sbatch

set -euo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"
export OMP_NUM_THREADS=4
LOG="logs/j22a_${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv
for phase in 1; do
  echo "=== phase $phase $(date +%T)"
  python scripts/gpu_queue.py jobs/j22a/phase_$phase.txt --gpus 4 --log-dir "$LOG/phase_$phase" || echo "=== phase $phase: some commands FAILED (see $LOG/phase_$phase)"
done
echo "=== done $(date +%T)"
