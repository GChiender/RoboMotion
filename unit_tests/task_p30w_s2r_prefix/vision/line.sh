#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
d="$PWD/unit_tests/task_p30w_s2r_prefix/vision"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
target=$(realpath "${2:-$d}")
python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$d" --task vision --phase "$1" -- "$HOME/miniconda3/envs/isaaclab/bin/python" -B -m unittest discover -v -s "$target"
