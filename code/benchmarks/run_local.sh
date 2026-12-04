#!/bin/bash
# Run every line of a jobs file on this machine, PARALLEL runs at a time.
#
#   ./run_local.sh jobs/smoke.txt          # PARALLEL defaults to half the cores
#   ./run_local.sh jobs/classic.txt 6
#   PY=~/venvs/rl/bin/python THREADS=2 ./run_local.sh jobs/mujoco.txt 4
#
# Logs go to logs/<jobs-name>/; finished runs are skipped on re-run (see run_one.sh).
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
JOBS=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
CORES=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)
PARALLEL=${2:-$(( CORES > 1 ? CORES / 2 : 1 ))}
N=$(grep -c . "$JOBS")

echo "running $N runs from $JOBS, $PARALLEL at a time"
seq 1 "$N" | xargs -P "$PARALLEL" -I{} "$HERE/run_one.sh" "$JOBS" {} || true
FAILED=$(grep -L '^### exit=0$' "${LOG_DIR:-$HERE/logs/$(basename "$JOBS" .txt)}"/*.log 2>/dev/null | wc -l | tr -d ' ')
echo "finished; $FAILED run(s) without a clean exit (re-run this command to retry them)"
