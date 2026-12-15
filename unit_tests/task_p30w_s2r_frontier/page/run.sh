#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
root=$PWD
cd "$root/unit_tests/task_p30w_s2r_frontier/page"
mkdir -p unit_tests/control
e=$(/usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root . --task control --phase "$1" -- "$py" -B -m unittest discover -v -s "${2:-$PWD}") || { echo "$e"; cat "$e/stderr.log"; exit 1; }
echo "$e"; cat "$e/stderr.log"
