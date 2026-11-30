#!/bin/bash
#SBATCH --job-name=eoup_j15_base_bio
#SBATCH --account=hai_1367
#SBATCH --partition=dc-hwai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#
# J15 (Part 2b C): BioMassters validation heads on TerraMind-base, completing J12 (D28: conv heads 20 epochs).
#   sbatch jobs/j15.sbatch

set -euo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"
export OMP_NUM_THREADS=4
export EOUP_ENCODER=base
LOG="logs/j15_${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv
for phase in 1; do
  echo "=== phase $phase $(date +%T)"
  python scripts/gpu_queue.py jobs/j15/phase_$phase.txt --gpus 4 --log-dir "$LOG/phase_$phase"
done
echo "=== done $(date +%T)"
