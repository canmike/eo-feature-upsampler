#!/bin/bash
#SBATCH --job-name=eoup_j18_val
#SBATCH --account=hai_1367
#SBATCH --partition=dc-hwai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64            # max: 64 physical cores (128 threads)
#SBATCH --time=11:00:00
#SBATCH --output=logs/%x_%j.out
#
# J18 (docs/PART2C_PLAN.md, validation; EOUP_ENCODER=base): E1 JAFAR/FeatUp/UPLiFT trained for TerraMind-base (cap 200 min)
# and their validation heads; E0 base caches; E5 no-upsampling heads; E2 control training features; step 2.12(b) decoder
# arms (UPerNet, + raw bands, + ours; 3 seeds) and their validation scores with our scorer. No test split is touched.
#   sbatch jobs/j18.sbatch

set -euo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"
export OMP_NUM_THREADS=4
export EOUP_ENCODER=base
LOG="logs/j18_${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv
for phase in 1 2; do
  echo "=== phase $phase $(date +%T)"
  python scripts/gpu_queue.py jobs/j18/phase_$phase.txt --gpus 4 --log-dir "$LOG/phase_$phase" || echo "=== phase $phase: some commands FAILED (see $LOG/phase_$phase)"
done
echo "=== done $(date +%T)"
