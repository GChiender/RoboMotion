#!/usr/bin/env bash
set -eu
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
Y="${P30W_PYTHON:-$HOME/miniconda3/envs/p30-sim2sim/bin/python}"
J=unit_tests/task_p30w_s2r_clock/edge
P="${P30W_PROJECT:-$HOME/Workspace/RoboDog}/实验"
A="$P/P30W_仿真训练/手动双向三圈_20261212T100859Z/原厂策略闭环"
D="$P/P30W_动作整理/手动双向三圈_20261212T100859Z/主操作段_原频率.npz"
C="$P/P30W_运动采集/步控_20261212T022002_376950376Z"
O="${1:?provide a new output directory}"
[[ ! -e "$O" ]]
args=("$D" "$C/离线仿真/跨场同指令验证_01/输入" "$C/自动补录" "$A/轮轴响应01/转向输入/inputs.json" "$A/跨速接触01/跨速积分/policy.json")
"$Y" -B -m unittest discover -s "$J" -v
"$Y" -B -m s2r_clock.edge_response "${args[@]}" "$A/周期复核/边沿证据/逐边沿.csv" "$O"
"$Y" -B -m s2r_clock.edge_verify "${args[@]}" "$O"
"$Y" -B -m s2r_clock.edge_grid "${args[@]}" "$O"
