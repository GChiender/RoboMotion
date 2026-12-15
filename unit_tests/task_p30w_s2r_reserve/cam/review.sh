#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" OPENCV_OPENCL_RUNTIME=disabled
py=$HOME/miniconda3/envs/isaaclab/bin/python
dest=$1
echo "0485d0cb704fe0f47171212f92b069853b7c3c878588111fa76377231541cadf  $dest/冻结.json" | sha256sum -c -
date -u
"$py" -Bu -m s2r_reserve.cam_source "$dest/复验" review
"$py" -Bu -m s2r_reserve.cam_eval "$dest" 复验
