#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
dp=unit_tests/task_p30w_s2r_settle/rgb
src=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉
dst="$src/${1:?specify a new replay name}"
[[ "$1" != */* && ! -e "$dst" && ! -L "$dst" ]]
date -u
for i in read drive controls blind; do
 "$py" -B -m "s2r_settle.rgb_$i" "$dst"
done
"$py" -B "$dp/verify.py" "$dst"
date -u
