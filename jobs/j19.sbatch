#!/bin/bash
#SBATCH --job-name=eoup_j19_test
#SBATCH --account=hai_1367
#SBATCH --partition=dc-hwai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64            # max: 64 physical cores (128 threads)
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#
# J19 (docs/PART2C_PLAN.md, test after the G2c gate; EOUP_ENCODER=base): E1, E2, E5 and step 2.12(b) scored once on test (D38).
#   sbatch jobs/j19.sbatch

set -euo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"
export OMP_NUM_THREADS=4
export EOUP_ENCODER=base
LOG="logs/j19_${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv
for phase in 1 2; do
  echo "=== phase $phase $(date +%T)"
  python scripts/gpu_queue.py jobs/j19/phase_$phase.txt --gpus 4 --log-dir "$LOG/phase_$phase" || echo "=== phase $phase: some commands FAILED (see $LOG/phase_$phase)"
done
echo "=== done $(date +%T)"
