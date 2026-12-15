#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
source unit_tests/task_p30w_s2r_continuum/main/cpu.sh
p=unit_tests/task_p30w_sim_console/radius/physics
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
name=${1:-repeat-$(date +%s%N)}
"$py" -B "$p/measure_extended.py" "$p/$name" "${2:-6}"
"$py" -B "$p/fit.py" "$name"
