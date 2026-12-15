#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
t=$PWD/unit_tests/task_p30w_s2r_recovery/budget
r=${P30W_TEST_RUNNER:-unit_test_line.py}
d=$(python3 "$r" --root "$t" --task control --phase "$1" -- "$HOME/miniconda3/envs/p30-sim2sim/bin/python" -B -m unittest discover -v -s "$t") || { cat "$d/stderr.log";exit 1; }
cat "$d/stderr.log"
