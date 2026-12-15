#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d=$PWD/Tools/p30w_motion
s=$d/s2r_arrival
t=$PWD/unit_tests/task_p30w_s2r_arrival/drift
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
export PYTHONPATH=$d:$PWD/Tools OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false PYTHONDONTWRITEBYTECODE=1
tmp=$(mktemp -d "$t/replay.XXXXXXXX")
echo "$tmp"
case "${1:-check}" in
 simulate)
  "$py" "$s/drift_run.py" "$o" "$tmp/pilot" pilot
  "$py" "$s/drift_run.py" "$o" "$tmp/early" "$t/early.json"
  for batch in early pilot;do
   diff -qr --exclude=plan.json "$tmp/$batch" "$t/$batch"
  done
  "$py" "$s/drift_score.py" "$o" "$tmp/pilot" "$tmp/early"
  for f in pilot.csv early.csv;do cmp "$tmp/$f" "$t/$f";done ;;
 check)
  "$py" "$s/drift_scan.py" "$o/视觉/接近串联01" "$tmp/停段.csv"
  "$py" "$s/drift_filter.py" "$o" "$tmp/复测范围.csv"
  for f in 复测范围.csv 停段.csv;do cmp "$tmp/$f" "$t/$f";done
  for batch in early pilot;do cp -a "$t/$batch" "$tmp/$batch";done
  "$py" "$s/drift_score.py" "$o" "$tmp/pilot" "$tmp/early"
  for f in pilot.csv early.csv;do cmp "$tmp/$f" "$t/$f";done
  "$py" "$s/drift_limits.py" "$t/early" "$t/fork2" "$tmp/check"
  diff -qr "$tmp/check" "$t/check" ;;
 chain)
  "$py" "$s/drift_chain.py" "$o" "$t/early" "$tmp/events"
  diff -qr "$tmp/events" "$t/events" ;;
 fork)
  "$py" "$s/drift_traction.py" "$t/early" "$tmp/fork2"
  diff -qr "$tmp/fork2" "$t/fork2"
  "$py" "$s/drift_limits.py" "$t/early" "$tmp/fork2" "$tmp/check"
  diff -qr "$tmp/check" "$t/check" ;;
 *) exit 2 ;;
esac
echo "MATCH ${1:-check}"
