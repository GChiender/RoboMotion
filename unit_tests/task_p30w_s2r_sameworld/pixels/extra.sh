#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
source unit_tests/task_p30w_s2r_continuum/main/cpu.sh
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
# Exclude cases already being rerendered by the first spare job.
taskset -c 8,10,12,14 "$HOME/miniconda3/envs/p30-sim2sim/bin/python" -Bu - 4 "$@" <<'PY'
import sys
from s2r_sameworld import pixels_spare
in_progress = set(sys.argv[2:])
pixels_spare.JOBS = [j for j in pixels_spare.JOBS if j[1] not in in_progress]
pixels_spare.main()
PY
