#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
d="$PWD/unit_tests/task_p30w_s2r_watch/time"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
out=$(mktemp -d "$d/replay.XXXXXXXX")/output
echo "$out"
"$HOME/miniconda3/envs/p30-sim2sim/bin/python" -Bu -m s2r_watch.time_run "$out"
for f in "$d"/正式/*.{json,csv};do cmp "$f" "$out/$(basename "$f")";done
echo MATCH
