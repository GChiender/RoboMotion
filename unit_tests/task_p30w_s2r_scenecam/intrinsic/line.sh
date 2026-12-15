#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_scenecam/intrinsic"
export CUDA_VISIBLE_DEVICES="" OPENCV_OPENCL_RUNTIME=disabled PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
target=${2:-$t}
target=$(realpath "$target")
python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$t" --task intrinsic --phase "$1" -- "$HOME/miniconda3/envs/isaaclab/bin/python" -B -m unittest discover -v -s "$target"
