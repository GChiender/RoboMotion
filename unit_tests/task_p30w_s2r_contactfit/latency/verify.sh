#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
ref=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/原厂策略闭环/起动区间01
work=unit_tests/task_p30w_s2r_contactfit/latency
for x in plan.md long.md sensitivity.md probe.log;do
    test -f "$work/$x" || cp -n "$ref/${x/.log/.txt}" "$work/$x"
    cmp "$ref/${x/.log/.txt}" "$work/$x"
done
temp=$(mktemp -d)
out=$temp/new
date -u
"$py" -B -m s2r_contactfit.latency_sources "$out"
"$py" -B -m s2r_contactfit.latency_run "$out"
"$py" -B -m s2r_contactfit.latency_grid "$out" "$out"
for f in "$out"/*;do cmp "$f" "$ref/${f##*/}";done
echo MATCH
date -u
