#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
python="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
runner="${P30W_TEST_RUNNER:-unit_test_line.py}"
res=$(/usr/bin/python3 "$runner" --root . --task task_p30w_s2r_sentinel --phase "$1" -- "$python" -B -m unittest discover -v -s "$PWD/unit_tests/task_p30w_s2r_sentinel/sweep")
echo "$res"
tail -6 "$res/stderr.log"
