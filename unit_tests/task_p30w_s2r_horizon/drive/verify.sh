#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
P="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
w=$HOME/Workspace/RoboDog
o="$w/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z"
b="$o/原厂策略闭环"
C="$w/实验/P30W_运动采集/步控_20261212T022002_376950376Z"
D="$w/实验/P30W_动作整理/手动双向三圈_20261212T100859Z/主操作段_原频率.npz"
args=("$b/轮轴响应01/转向输入" "$D" "$C/离线仿真/跨场同指令验证_01/输入" "$C/自动补录" "$o/转向模型" "$b/跨速接触01/跨速积分" "$b/滚动初速01" "$b/初速置信01")
src="$b/转向机理01"
out=${1:-$(mktemp -d)/charts}
test ! -e "$out"
date -u
if [[ ${2:-verify} == fresh ]]; then
  for stage in train review; do
    "$P" -B -m s2r_horizon.drive_run "${args[@]}" "$out" "$stage"
  done
  for stage in 开发 复验; do
    "$P" -B -m s2r_horizon.drive_replay "${args[@]}" "$out" "$stage"
  done
  data=$out
else
  data=$src
fi
"$P" -B -m s2r_horizon.drive_run "${args[@]}" "$data" verify
"$P" -B -m s2r_horizon.drive_replay "${args[@]}" "$data" verify
"$P" -B -m s2r_horizon.drive_score "${args[@]}" "$data" "$out"
"$P" -B -m s2r_horizon.drive_alias "$out" "$out"
for f in "$out"/*;do cmp "$f" "$src/${f##*/}";done
date -u
echo 'MATCH'
