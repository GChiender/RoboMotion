#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
source unit_tests/task_p30w_s2r_continuum/main/cpu.sh
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
exec taskset -c 0-7,16-23,28-31 "$HOME/miniconda3/envs/p30-sim2sim/bin/python" -Bum s2r_sameworld.pixels "$@"
