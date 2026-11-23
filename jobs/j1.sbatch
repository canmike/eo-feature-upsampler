#!/bin/bash
#SBATCH --job-name=eoup_j1_pangaea
#SBATCH --account=hai_1367
#SBATCH --partition=dc-hwai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64            # max: 64 physical cores (128 threads)
#SBATCH --time=01:15:00
#SBATCH --output=logs/%x_%j.out
#
# J1 (docs/PART1_PLAN.md): step 1.1 reproduction check + step 1.14 UNet references, packed
# onto the node's 4 GPUs by scripts/gpu_queue.py.
#   sbatch jobs/j1.sbatch

set -euo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"
export OMP_NUM_THREADS=4
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/gpu_queue.py jobs/j1_commands.txt --gpus 4 --log-dir "logs/j1_${SLURM_JOB_ID}"
