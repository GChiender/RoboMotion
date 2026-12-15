#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_lighting/motion"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
target=${2:-$t}
target=$(realpath "$target")
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false
python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$t" --task motion --phase "$1" -- "$HOME/miniconda3/envs/${4:-p30-sim2sim}/bin/python" -B -m unittest discover -v -s "$target" -p "${3:-test*.py}"
