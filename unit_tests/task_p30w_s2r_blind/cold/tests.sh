#!/bin/bash
set -eu
cd "$(dirname "$0")/../../.."
root=$PWD/unit_tests/task_p30w_s2r_blind/cold
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
suite=$root
if [[ $# -gt 1 ]]; then suite=$PWD/unit_tests/$2;fi
/usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$root" --task cold --phase "$1" -- "$py" -B -m unittest discover -v -s "$suite"
