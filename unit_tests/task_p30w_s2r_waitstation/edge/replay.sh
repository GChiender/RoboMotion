#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d=$PWD/unit_tests/task_p30w_s2r_waitstation/edge
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
cv=$HOME/miniconda3/envs/isaaclab/bin/python
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OPENCV_OPENCL_RUNTIME=disabled
mode=${1:-verify}
[[ "$mode" == verify || "$mode" == audit ]] || exit 2
sha256sum --quiet -c "$d/SHA256SUMS"
"$py" -B -m unittest discover -v -s "$d"
scratch=$(mktemp -d)
trap 'rm -r -- "$scratch"' EXIT
if [[ "$mode" == verify ]];then
   "$py" -Bu -m s2r_waitstation.edge_sweep "$scratch/照明" 3
   "$py" -Bu -m s2r_waitstation.edge_guard_run "$scratch/追加" 3
fi
"$py" -Bu -m s2r_waitstation.edge_mask "$scratch/遮挡"
"$py" -Bu -m s2r_waitstation.edge_stress "$scratch/遮挡"
"$cv" -Bu -m s2r_waitstation.edge_real "$scratch/实录"
for f in "$scratch"/*/*.csv;do cmp "$f" "$d/正式/${f##*/}";done
"$py" -B -m s2r_waitstation.edge_check "$d/正式"
echo "MATCH edge $mode"
