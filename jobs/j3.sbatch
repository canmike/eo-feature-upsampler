#!/bin/bash
#SBATCH --job-name=eoup_j3_followup
#SBATCH --account=hai_1367
#SBATCH --partition=dc-hwai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64            # max: 64 physical cores (128 threads)
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x_%j.out
#
# J3: Part 1 runs lost to J2's time limit, plus the S1-guidance fix (decisions D27, D28).
#   sbatch jobs/j3.sbatch

set -euo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"
export OMP_NUM_THREADS=4
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/gpu_queue.py jobs/j3_commands.txt --gpus 4 --log-dir "logs/j3_${SLURM_JOB_ID}"
