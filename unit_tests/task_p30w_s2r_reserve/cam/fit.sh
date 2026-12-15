#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" OPENCV_OPENCL_RUNTIME=disabled
base=$PWD/unit_tests/task_p30w_s2r_reserve/cam
py=$HOME/miniconda3/envs/isaaclab/bin/python
dest=$1
mkdir "$dest"
"$py" -Bu -m s2r_reserve.cam_source "$dest/开发" development
"$py" -Bu -m s2r_reserve.cam_fit "$dest"
echo "71023929fe8e25c1dfa41e5950b2b83c0bfea221a47217a6ea555d9be24690f2  $dest/模型.csv" | sha256sum --quiet -c -
"$py" -Bu -m s2r_reserve.cam_eval "$dest" 开发
date -u
sha256sum "$dest/冻结.json"
