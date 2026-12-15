#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
export PYTHONPATH=$PWD/Tools/p30w_motion:$PWD/Tools PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
here=$PWD/unit_tests/task_p30w_s2r_recovery/timing
cd "$here"
/usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root . --task control --phase "$1" -- "$HOME/miniconda3/envs/p30-sim2sim/bin/python" -B -m unittest discover -v -s "${2:-$here}"
