#!/usr/bin/env bash
set -euo pipefail
taskset -pc 0-3 $$ >/dev/null
cd "$(dirname "$0")/../../.."
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" LANGCHAIN_TRACING_V2=false LANGSMITH_TRACING=false MUJOCO_GL=disable HF_HUB_OFFLINE=1
t=$PWD/unit_tests/task_p30w_s2r_continuum/runclock
p="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
cd "$t"
/usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root . --task runclock --phase "$1" -- "$p" -B -m unittest discover -v -s "${2:-$t}" -p "${3:-test_*.py}"
