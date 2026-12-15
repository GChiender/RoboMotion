#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" OPENCV_OPENCL_RUNTIME=disabled
base=$PWD/unit_tests/task_p30w_s2r_reserve/cam
py=$HOME/miniconda3/envs/isaaclab/bin/python
dest=$(mktemp -d "$base/replay.XXXXXXXX")/result
echo "$dest"
bash "$base/fit.sh" "$dest"
bash "$base/review.sh" "$dest"
"$py" -Bu -m s2r_reserve.cam_probe "$dest"
diff -qr -x '*.md' "$base/正式" "$dest"
echo MATCH
"$py" -B "$base/check.py" "$dest"
"$py" -B -m s2r_reserve.cam_view "$dest"
cmp "$base/姿态对照.html" "$(dirname "$dest")/姿态对照.html"
bash "$base/view.sh" "$(dirname "$dest")/姿态对照.html"
