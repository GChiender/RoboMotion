#!/usr/bin/env bash
set -eu
root=$PWD
t="$root/unit_tests/task_p30w_s2r_contactfit/vision"
cd "$t"
export PYTHONPATH="$root/Tools/p30w_motion:$root/Tools" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
/usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root . --task control --phase "$1" -- "$HOME/miniconda3/envs/isaaclab/bin/python" -B -m unittest discover -v -s "${2:-$t}"
