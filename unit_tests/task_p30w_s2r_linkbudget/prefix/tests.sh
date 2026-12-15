#!/bin/bash
set -eu
cd "$(dirname "$0")/../../.."
root="$PWD/unit_tests/task_p30w_s2r_linkbudget/prefix"
suite="$root"
if [[ $1 == regression ]];then suite="$PWD/unit_tests/task_p30w_s2r_support/main";fi
mkdir -p "$root/unit_tests/task_p30w_s2r_linkbudget"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec /usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$root" --task task_p30w_s2r_linkbudget --phase "$1" -- "$HOME/miniconda3/envs/p30-sim2sim/bin/python" -B -m unittest discover -v -s "$suite"
