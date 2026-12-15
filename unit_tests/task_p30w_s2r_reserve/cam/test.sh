#!/bin/bash
set -eu
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" OPENCV_OPENCL_RUNTIME=disabled
base=$PWD/unit_tests/task_p30w_s2r_reserve/cam
cmd="${P30W_TEST_RUNNER:-unit_test_line.py}"
rc=0; out=$(python3 "$cmd" --root "$base" --task camera --phase "$1" -- "$HOME/miniconda3/envs/isaaclab/bin/python" -B -m unittest discover -v -s "${2:-$base}") || rc=$?
echo "$out"
cat "$out/stderr.log"
exit "$rc"
