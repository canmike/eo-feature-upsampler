#!/bin/bash
#SBATCH --job-name=eoup_j7_test
#SBATCH --account=hai_1367
#SBATCH --partition=dc-hwai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64            # max: 64 physical cores (128 threads)
#SBATCH --time=02:45:00
#SBATCH --output=logs/%x_%j.out
#
# J7 (docs/PART2_PLAN.md): steps 2.9-2.12 on the TEST split, after G1 approval and the step 2.8
# freeze of run A (results/step_2_8_freeze.json). Phase 1 caches test inputs, phase 2 scores every
# method (validation choices only), phase 3 adds Upsample Anything once its test fits exist.
#   sbatch jobs/j7.sbatch

set -euo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"
export OMP_NUM_THREADS=4
LOG="logs/j7_${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv
for phase in 1 2 3; do
  echo "=== phase $phase $(date +%T)"
  python scripts/gpu_queue.py jobs/j7/phase_$phase.txt --gpus 4 --log-dir "$LOG/phase_$phase" || echo "=== phase $phase: some commands FAILED (see $LOG/phase_$phase)"
done
echo "=== done $(date +%T)"
