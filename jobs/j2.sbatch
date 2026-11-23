#!/bin/bash
#SBATCH --job-name=eoup_j2_part1
#SBATCH --account=hai_1367
#SBATCH --partition=dc-hwai
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64            # max: 64 physical cores (128 threads)
#SBATCH --time=02:15:00
#SBATCH --output=logs/%x_%j.out
#
# Part 1 main job (docs/PART1_PLAN.md: J2 + J3 + J4 in one allocation, to avoid three
# multi-hour queue waits). Each phase packs its commands onto the 4 GPUs (gpu_queue.py).
#   A  windows, inputs, TerraMind-tiny features; steps 1.5/1.6
#   B  released upsamplers: AnyUp, NAF features; Upsample Anything kernel fits
#   C  Upsample Anything features at the sampled pixels
#   -- gate: skip D if the step 1.1 reproduction check (J1) failed
#   D  heads for steps 1.4, 1.8, 1.10-1.13; step 1.14 TerraMind-tiny + UPerNet
#   sbatch jobs/j2.sbatch

set -euo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"
export OMP_NUM_THREADS=4
LOG="logs/j2_${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv
for phase in a b c; do
  echo "=== phase ${phase^^} $(date +%T)"
  python scripts/gpu_queue.py jobs/j2/phase_${phase}.txt --gpus 4 --log-dir "$LOG/phase_$phase"
done
echo "=== gate $(date +%T)"
set +e; python scripts/check_reproduction.py; rc=$?; set -e
if [[ $rc -eq 1 ]]; then echo "step 1.1 reproduction FAILED: skipping phase D"; exit 1; fi
echo "=== phase D $(date +%T)"
python scripts/gpu_queue.py jobs/j2/phase_d.txt --gpus 4 --log-dir "$LOG/phase_d"
echo "=== done $(date +%T)"
