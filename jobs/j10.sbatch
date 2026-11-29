#!/bin/bash
#SBATCH --job-name=eoup_j10_p2b_val
#SBATCH --account=hai_1367
#SBATCH --partition=dc-hwai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#
# J10 (docs/PART2B_PLAN.md, packages A and B, validation only): trains JAFAR, FeatUp-JBU and
# UPLiFT for TerraMind-tiny (D41) and runs the Part 1 diagnostics on the GEO-Bench tasks (D42);
# phase 2 trains the linear heads. No test split is touched.
#   sbatch jobs/j10.sbatch

set -euo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"
export OMP_NUM_THREADS=4
LOG="logs/j10_${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv
for phase in 1 2; do
  echo "=== phase $phase $(date +%T)"
  python scripts/gpu_queue.py jobs/j10/phase_$phase.txt --gpus 4 --log-dir "$LOG/phase_$phase"
done
echo "=== done $(date +%T)"
