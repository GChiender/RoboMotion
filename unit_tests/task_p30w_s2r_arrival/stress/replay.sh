#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d=$PWD/Tools/p30w_motion
s=$d/s2r_arrival
t=$PWD/unit_tests/task_p30w_s2r_arrival/drift
x=$PWD/unit_tests/task_p30w_s2r_arrival/stress
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
export PYTHONPATH=$d:$PWD/Tools OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false PYTHONDONTWRITEBYTECODE=1
sha256sum --quiet -c "$t/SHA256SUMS"
tmp=$(mktemp -d "$x/replay.XXXXXXXX")
echo "$tmp"
case "${1:-check}" in
 simulate)
   "$py" "$s/pulse_stress.py" "$t" "$tmp/fork"
   diff -qr "$x/fork" "$tmp/fork"
   "$py" "$s/pulse_stress_score.py" "$t" "$tmp/fork" "$tmp/check"
   diff -qr "$x/check" "$tmp/check";;
 check)
   "$py" "$s/pulse_stress_score.py" "$t" "$x/fork" "$tmp/check"
   diff -qr "$x/check" "$tmp/check";;
 link)
   "$py" "$s/pulse_stress_link.py" "$t" "$x" "$t/../main/限时补偿" "$tmp/时钟对照.csv"
   cmp "$tmp/时钟对照.csv" "$x/时钟对照.csv";;
 monitor)
   "$py" "$s/pulse_stress_watch.py" "$t" "$x/fork" "$tmp/watch"
   diff -qr "$x/watch" "$tmp/watch";;
 *) exit 2;;
esac
echo "MATCH ${1:-check}"
