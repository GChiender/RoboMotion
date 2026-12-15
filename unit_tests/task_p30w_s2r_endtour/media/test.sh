#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/../../../Tools/p30w_motion/s2r_endtour"
export OPENCV_OPENCL_RUNTIME=disabled OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
taskset -c 0 /usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$PWD" --task media --phase "$1" -- /usr/bin/python3 -B -m unittest discover -v -s unit_tests/media -p "${2:-test_*.py}"
