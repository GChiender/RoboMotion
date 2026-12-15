#!/usr/bin/env bash
# Stand transition, strictly offline. Only write in the current task folder.
set -euo pipefail
cd "$(dirname "$0")/../../.."
u="$PWD/unit_tests/task_p30w_s2r_recovery/timing"
export PYTHONPATH=$PWD/Tools/p30w_motion:$PWD/Tools PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
w=$HOME/Workspace/RoboDog/实验
id=手动双向三圈_20261212T100859Z
o="$w/P30W_仿真训练/$id"
main="$w/P30W_动作整理/$id/主操作段_原频率.npz"
old="$w/P30W_运动采集/步控_20261212T022002_376950376Z/离线仿真/跨场同指令验证_01/输入"
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
lp=$HOME/miniconda3/envs/isaaclab/bin/python
d=$(mktemp -d "$u/replay.XXXXXXXX")
echo "$d"
"$py" -B -m s2r_recovery.time_source "$main" "$old" "$d"
"$py" -B -m s2r_recovery.time_replay "$main" "$old" "$d/旧输入" zero
"$py" -B -m s2r_recovery.time_replay "$main" "$old" "$d/平滑输入" release
"$py" -B -m s2r_recovery.time_predict "$o" "$main" "$old" "$d/平滑输入" "$d/预测"
"$lp" -B -m s2r_recovery.time_bound "$d/预测"
"$py" -B -m s2r_recovery.time_verify "$main" "$old" "$d"
diff -qr -x 时标.md "$u/正式" "$d"
echo 'All datasets match.'
