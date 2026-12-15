#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
source unit_tests/task_p30w_s2r_continuum/main/cpu.sh
p=unit_tests/task_p30w_sim_console/turn/physics
"$HOME/miniconda3/envs/p30-sim2sim/bin/python" -B "$p/check.py" "$p/${1:-recheck-$(date -u +%Y%m%dT%H%M%S%N)}"
