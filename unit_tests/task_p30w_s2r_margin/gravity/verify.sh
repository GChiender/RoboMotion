#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
w=$HOME/Workspace/RoboDog
o="$w/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z"
b="$o/原厂策略闭环"
C="$w/实验/P30W_运动采集/步控_20261212T022002_376950376Z"
D="$w/实验/P30W_动作整理/手动双向三圈_20261212T100859Z/主操作段_原频率.npz"
inputs=("$b/轮轴响应01/转向输入" "$D" "$C/离线仿真/跨场同指令验证_01/输入" "$C/自动补录" "$o/转向模型" "$b/跨速接触01/跨速积分")
ref="$b/惯性对齐01"
tests=unit_tests/task_p30w_s2r_margin/gravity
for i in plan.md extra.md cross.md;do
    test -f "$tests/$i" || cp -n "$ref/$i" "$tests/$i"
    cmp "$ref/$i" "$tests/$i"
done
temp=$(mktemp -d)
out=$temp/sim
date -u
"$py" -B -m unittest discover -s "$tests"
"$py" -B -m s2r_margin.gravity_run "${inputs[@]}" "$b" "$out"
"$py" -B -m s2r_margin.gravity_score "$o" "$out"
"$py" -B -m s2r_margin.gravity_cross "$out" "$o" "$out"
for f in "$out"/*;do cmp "$f" "$ref/${f##*/}";done
echo MATCH
date -u
