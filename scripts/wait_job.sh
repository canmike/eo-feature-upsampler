#!/bin/bash
# Background checker for a SLURM job: poll sacct until the job reaches a terminal state,
# then print the final state, elapsed time and the tail of its log.
#
#   scripts/wait_job.sh <jobid> [log_file] [poll_seconds]
#
# Exit code: 0 if every task COMPLETED, 1 otherwise.

set -uo pipefail
JOB="$1"
LOG="${2:-}"
POLL="${3:-60}"
TERMINAL="COMPLETED|FAILED|TIMEOUT|OUT_OF_MEMORY|CANCELLED|NODE_FAIL|PREEMPTED|BOOT_FAIL|DEADLINE"

while true; do
  # One line per job/array task (-X: allocations only).
  STATES=$(sacct -j "$JOB" -X -n -P -o State 2>/dev/null | awk '{print $1}' | sort -u)
  if [[ -n "$STATES" ]] && ! echo "$STATES" | grep -qvE "^($TERMINAL)$"; then
    break
  fi
  sleep "$POLL"
done

echo "=== job $JOB finished: $(echo $STATES | tr '\n' ' ')"
sacct -j "$JOB" -X -o JobID,JobName%30,State,Elapsed,NodeList
if [[ -n "$LOG" && -f "$LOG" ]]; then
  echo "=== tail of $LOG"
  tail -n 40 "$LOG"
fi
[[ "$STATES" == "COMPLETED" ]]
