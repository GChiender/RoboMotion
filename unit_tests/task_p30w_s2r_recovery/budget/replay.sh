#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
t=$PWD/unit_tests/task_p30w_s2r_recovery/budget
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
tmp=$(mktemp -d "$t/replay.XXXXXXXX")
echo "$tmp"
"$py" -B -m s2r_recovery.budget_replay "$tmp/data"
"$py" -B -m s2r_recovery.budget_check "$tmp/data"
for f in "$tmp"/data/*;do cmp "$f" "$t/正式/$(basename "$f")";done
echo MATCH
