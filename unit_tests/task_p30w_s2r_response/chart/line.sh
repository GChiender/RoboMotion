#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
d="$PWD/unit_tests/task_p30w_s2r_response/chart"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
target=$(realpath "${2:-$d}")
/usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$d" --task chart --phase "$1" -- "$HOME/miniconda3/envs/p30-sim2sim/bin/python" -B -m unittest discover -v -s "$target"
