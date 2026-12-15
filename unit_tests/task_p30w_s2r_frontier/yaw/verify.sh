#!/usr/bin/env bash
# Four historical event prefixes. No network, live model or robot client.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH=$PWD/Tools/p30w_motion:$PWD/Tools PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
src=$HOME/Workspace/RoboDog/实验
o="$src/P30W_仿真训练/手动双向三圈_20261212T100859Z"
raw="$src/P30W_动作整理/手动双向三圈_20261212T100859Z/主操作段_原频率.npz"
ref="$o/原厂策略闭环/制动力矩01"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
here=$PWD/unit_tests/task_p30w_s2r_frontier/yaw
work=$(mktemp -d "$here/replay.XXXXXXXX")
echo "$work"
"$py" -B -m s2r_frontier.yaw_run "$o" "$raw" "$work/out"
"$py" -B -m s2r_frontier.yaw_score "$o" "$raw" "$work/out"
for f in "$work/out/"*;do cmp "$f" "$ref/${f##*/}";done
cmp "$here/plan.md" "$ref/plan.md"
cmp "$here/budget.md" "$ref/budget.md"
if [[ -f "$ref/SHA256SUMS" ]];then (cd "$ref";sha256sum --quiet -c SHA256SUMS);fi
echo MATCH
