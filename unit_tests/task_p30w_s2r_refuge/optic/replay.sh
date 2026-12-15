#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" OPENCV_OPENCL_RUNTIME=disabled
v="$PWD/unit_tests/task_p30w_s2r_refuge/optic"
py="$HOME/miniconda3/envs/isaaclab/bin/python"
tmp=$(mktemp -d "$v/.replay.XXXXXXXX")
trap 'rm -f "$tmp"/{逐帧.csv,时移.csv,误差.csv,依据.json,错位对照.csv}; rmdir "$tmp"' EXIT
"$py" -B -m unittest discover -v -s "$v"
"$py" -Bu -m s2r_refuge.optic_audit "$tmp"
"$py" -Bu -m s2r_refuge.optic_control "$tmp"
for name in 逐帧.csv 时移.csv 误差.csv 依据.json 错位对照.csv; do
    cmp "$v/正式/$name" "$tmp/$name"
    echo "复核一致 $name"
done
