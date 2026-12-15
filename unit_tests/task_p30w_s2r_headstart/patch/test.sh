#!/usr/bin/env bash
set -euo pipefail
taskset -pc 24,25 $$ >/dev/null
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_headstart/patch"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
/usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$t" --task patch --phase "$1" -- "$HOME/miniconda3/envs/p30-sim2sim/bin/python" -B -m unittest discover -v -s "${2:-$t}" -p "${3:-test*.py}"
