#!/bin/bash
#SBATCH --job-name=eoup_j8_decoders
#SBATCH --account=hai_1367
#SBATCH --partition=dc-hwai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64            # max: 64 physical cores (128 threads)
#SBATCH --time=00:25:00
#SBATCH --output=logs/%x_%j.out
#
# J8: decoder test scores (step 2.9/2.10) that failed in J7.
#   sbatch jobs/j8.sbatch

set -euo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"
export OMP_NUM_THREADS=4
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/gpu_queue.py jobs/j8/commands.txt --gpus 4 --log-dir "logs/j8_${SLURM_JOB_ID}"
