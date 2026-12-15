#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
w="$PWD/unit_tests/task_p30w_s2r_arrival/long"
runner="${P30W_TEST_RUNNER:-unit_test_line.py}"
python3 "$runner" --root "$w" --task task_p30w_long --phase "$1" -- "$HOME/miniconda3/envs/p30-sim2sim/bin/python" -B -m unittest discover -v -s "${2:-$w}"
