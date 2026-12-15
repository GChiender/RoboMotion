#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
source unit_tests/task_p30w_s2r_continuum/main/cpu.sh
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
taskset -c 0-7,16-23,28-31 python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root unit_tests/task_p30w_s2r_sameworld/pixels --task audit --phase "$1" -- "$HOME/miniconda3/envs/p30-sim2sim/bin/python" -B -m unittest discover -v -s unit_tests/audit
