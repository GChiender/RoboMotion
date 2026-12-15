#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
t=$PWD/unit_tests/task_p30w_s2r_recovery/alarm
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
gpu=$HOME/miniconda3/envs/isaaclab/bin/python
src="$t/正式"
tmp=$(mktemp -d "$t/replay.XXXXXXXX")
echo "$tmp"
case "${1:-verify}" in
 verify) ;;
 raw)
    "$gpu" -B -m s2r_recovery.alarm_lab "$tmp/lab.csv"
    cmp "$tmp/lab.csv" "$src/lab.csv"
    ;;
 sample)
    "$gpu" -B -m s2r_recovery.alarm_sample "$tmp/sample.json"
    cmp "$tmp/sample.json" "$src/sample.json"
    ;;
 *) exit 2 ;;
esac
"$py" -B -m s2r_recovery.alarm_review "$src" "$tmp/正式"
"$py" -B -m s2r_recovery.alarm_queue "$tmp/正式"
for f in "$tmp"/正式/*;do cmp "$f" "$src/$(basename "$f")";done
echo "MATCH ${1:-verify}"
