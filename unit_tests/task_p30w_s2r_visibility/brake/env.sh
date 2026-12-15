#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
w=$HOME/Workspace/RoboDog/实验
id=手动双向三圈_20261212T100859Z
o="$w/P30W_仿真训练/$id"
main="$w/P30W_动作整理/$id/主操作段_原频率.npz"
old="$w/P30W_运动采集/步控_20261212T022002_376950376Z/离线仿真/跨场同指令验证_01/输入"
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
t="$PWD/unit_tests/task_p30w_s2r_visibility/brake"
