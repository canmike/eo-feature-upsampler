#!/bin/bash
#SBATCH --job-name=eoup_j14_geobench
#SBATCH --account=hai_1367
#SBATCH --partition=dc-hwai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#
# J14 (Part 2b B): GEO-Bench UPerNet/UNet references and test-split preparation (no scoring).
#   sbatch jobs/j14.sbatch

set -euo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"
export OMP_NUM_THREADS=4
LOG="logs/j14_${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/gpu_queue.py jobs/j14/phase_1.txt --gpus 4 --log-dir "$LOG"
for f in "$LOG"/*.log; do echo "== $f"; grep -E "it_per_s|done|Error|error" "$f" | tail -4 || true; done
echo "=== done $(date +%T)"
