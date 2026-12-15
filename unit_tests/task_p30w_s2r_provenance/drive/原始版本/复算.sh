#!/bin/bash
# 在原工程根下运行 bash 复算.sh 新目录。已有目录会拒绝写入。
set -euo pipefail
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
w=$HOME/Workspace/RoboDog
o=$w/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
b=$o/原厂策略闭环
C=$w/实验/P30W_运动采集/步控_20261212T022002_376950376Z
D=$w/实验/P30W_动作整理/手动双向三圈_20261212T100859Z/主操作段_原频率.npz
inputs=("$b/轮轴响应01/转向输入" "$D" "$C/离线仿真/跨场同指令验证_01/输入" "$C/自动补录" "$o/转向模型" "$b/跨速接触01/跨速积分" "$b/坡度辨识01")
r=${1:?需要新的结果目录}
test ! -e "$r"
for stage in train review;do "$py" -B -m s2r_provenance.drive_run "${inputs[@]}" "$r" "$stage";done
for stage in train review;do "$py" -B -m s2r_provenance.drive_gate "${inputs[@]}" "$r/一致性" "$stage";done
"$py" -B -m s2r_provenance.drive_verify "${inputs[@]}" "$r" | tee "$r/截断复算.txt"
"$py" -B -m s2r_provenance.drive_score "$r"
"$py" -B -m s2r_provenance.drive_trace "$r"
