#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source unit_tests/task_p30w_s2r_continuum/main/cpu.sh
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
p=unit_tests/task_p30w_radius_grid
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
"$py" -B "$p/sweep.py" "${1:-$p/repeat-$(date +%s%N)}" "${2:-12}"
