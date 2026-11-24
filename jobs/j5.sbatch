#!/bin/bash
#SBATCH --job-name=eoup_j5_train
#SBATCH --account=hai_1367
#SBATCH --partition=dc-hwai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64            # max: 64 physical cores (128 threads)
#SBATCH --time=03:40:00
#SBATCH --output=logs/%x_%j.out
#
# J5 (docs/PART2_PLAN.md): steps 2.5 + 2.6. Runs A, B, C, V3 train in parallel (60k steps each);
# each run's validation evaluation (features at the sampled pixels + linear heads, every task and
# subset) follows its training. A is the slowest run; its evaluation is spread over the 4 GPUs.
#   sbatch jobs/j5.sbatch

set -euo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"
export OMP_NUM_THREADS=4
LOG="logs/j5_${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv
for phase in 1 2; do
  echo "=== phase $phase $(date +%T)"
  python scripts/gpu_queue.py jobs/j5/phase_$phase.txt --gpus 4 --log-dir "$LOG/phase_$phase"
done
echo "=== done $(date +%T)"
