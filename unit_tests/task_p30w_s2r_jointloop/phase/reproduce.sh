#!/bin/bash
set -eu
P="${P30W_PROJECT:-$HOME/Workspace/RoboDog}"
J=unit_tests/task_p30w_s2r_jointloop/phase
Y="${P30W_PYTHON:-$HOME/miniconda3/envs/p30-sim2sim/bin/python}"
D="$P/实验"
O="$D/P30W_仿真训练/手动双向三圈_20261212T100859Z"
A="$O/原厂策略闭环"
S="$A/轮轴响应01/转向输入"
R="$D/P30W_动作整理/手动双向三圈_20261212T100859Z/主操作段_原频率.npz"
C="$D/P30W_运动采集/步控_20261212T022002_376950376Z"
V="$C/离线仿真/跨场同指令验证_01/输入"
B="${1:?provide new output directory}"
mkdir "$B"
args=("$S" "$R" "$V" "$C/自动补录" "$O/转向模型" "$A/跨速接触01/跨速积分")
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false MPLCONFIGDIR="$PWD/$J/mpl" XDG_CACHE_HOME="$PWD/$J/cache"
"$Y" -B -m unittest discover -s "$J" -v
"$Y" -B -m s2r_jointloop.phase "${args[@]}" "$B/辨识"
"$Y" -B -m s2r_jointloop.phase_predict "${args[@]}" "$B/辨识" "$B/闭环"
"$Y" -B -m s2r_jointloop.phase_period "${args[@]}" "$B/闭环" "$B/间歇"
"$Y" -B -m s2r_jointloop.phase_score "$S" "$B/闭环" "$B/分解"
"$Y" -B -m s2r_jointloop.phase_seed "$B/闭环" "$S" "$R" "$V" "$B/历史预测"
"$Y" -B -m s2r_jointloop.phase_validate "${args[@]}" "$B"
/usr/bin/python3 -B Tools/p30w_motion/s2r_jointloop/phase_chart.py "$B" "$B/轮速对照.png"
