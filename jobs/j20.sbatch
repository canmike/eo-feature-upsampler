#!/bin/bash
#SBATCH --job-name=eoup_j20_smoke
#SBATCH --account=hai_1367
#SBATCH --partition=dc-hwai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --time=00:50:00
#SBATCH --output=logs/%x_%j.out
#
# J20 (docs/PART2D_PLAN.md): smoke test of Part 2d on TerraMind-base: the four GEO-Bench-2 datasets end to end on a
# few chips (2 epochs; records and heads in cache/smoke_p2d), PASTIS at 128 px, the window refactor against recorded
# TerraMind-tiny validation scores, Upsample Anything throughput (1 vs 4 processes per GPU), UPerNet arms (1 epoch).
#   sbatch jobs/j20.sbatch

set -euo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"
export OMP_NUM_THREADS=4
LOG="logs/j20_${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/gpu_queue.py jobs/j20/phase_1.txt --gpus 4 --log-dir "$LOG" || echo "=== some commands FAILED (see $LOG)"
for f in "$LOG"/*.log; do echo "== $f"; grep -E "mIoU=|UA_FIT|windows|Error|error|Traceback" "$f" | tail -40; done
echo "=== done $(date +%T)"
