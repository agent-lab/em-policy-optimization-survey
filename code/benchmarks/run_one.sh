#!/bin/bash
# Run line INDEX (1-based) of a jobs file from suite.py, logging to logs/<jobs-name>/<run_id>.log.
#
#   ./run_one.sh jobs/smoke.txt 3
#
# A run whose log ends in "### exit=0" is skipped, so re-running a whole jobs file (locally or as
# a Slurm array) only redoes the runs that crashed, timed out or never started.
#
# Env vars: PY (interpreter, default python), THREADS (BLAS/torch threads; default the Slurm
# task's cores, else 1), LOG_DIR (default logs/<jobs-name>), GPUS (e.g. 0,1: one GPU per run,
# round-robin).
set -uo pipefail
set -f   # job args are plain tokens; never glob-expand them

HERE=$(cd "$(dirname "$0")" && pwd)
JOBS=$1
INDEX=$2

LINE=$(sed -n "${INDEX}p" "$JOBS")
if [[ -z "$LINE" ]]; then
  echo "no line $INDEX in $JOBS" >&2
  exit 1
fi
RUN_ID=${LINE%%$'\t'*}
ARGS=${LINE#*$'\t'}

LOG_DIR=${LOG_DIR:-$HERE/logs/$(basename "$JOBS" .txt)}
mkdir -p "$LOG_DIR"
LOG=$LOG_DIR/$RUN_ID.log
if [[ -f "$LOG" ]] && tail -n 1 "$LOG" | grep -q '^### exit=0$'; then
  echo "skip $RUN_ID (already finished)"
  exit 0
fi

# GPUS=0,1 spreads runs round-robin over those GPUs (by line number).
if [[ -n "${GPUS:-}" ]]; then
  IFS=, read -ra GPU_LIST <<< "$GPUS"
  export CUDA_VISIBLE_DEVICES=${GPU_LIST[$(( (INDEX - 1) % ${#GPU_LIST[@]} ))]}
fi

# Match threads to the cores actually granted; unpinned BLAS oversubscribes shared nodes.
THREADS=${THREADS:-${SLURM_CPUS_PER_TASK:-1}}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS
export PYTHONUNBUFFERED=1 WANDB__SERVICE_WAIT=300

cd "$HERE/.."   # the algorithm scripts live in control/
echo "start $RUN_ID  host=$(hostname) threads=$THREADS gpu=${CUDA_VISIBLE_DEVICES:-}  log=$LOG"
{
  echo "### $RUN_ID  host=$(hostname)  gpu=${CUDA_VISIBLE_DEVICES:-}  started=$(date -u +%FT%TZ)"
  echo "### ${PY:-python} $ARGS"
} > "$LOG"
# shellcheck disable=SC2086  # ARGS is intentionally word-split
"${PY:-python}" $ARGS >> "$LOG" 2>&1
CODE=$?
echo "### exit=$CODE" >> "$LOG"
echo "done  $RUN_ID  exit=$CODE"
exit $CODE
