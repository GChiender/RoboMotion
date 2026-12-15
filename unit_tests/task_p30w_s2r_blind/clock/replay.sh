#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_blind/clock"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
out=$(mktemp -d "$t/replay.XXXXXXXX")/output
echo "$out"
"$py" -Bu -m s2r_blind.clock_probe "$out"
"$py" -Bu -m s2r_blind.clock_shift "$out"
for item in "$t"/正式/*.{csv,json};do
  cmp "$item" "$out/$(basename "$item")"
done
echo MATCH
