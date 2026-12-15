#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_rate/ray"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
py="$HOME/miniconda3/envs/isaaclab/bin/python"
if [[ -f "$t/SHA256SUMS" ]];then sha256sum --quiet -c "$t/SHA256SUMS";fi
case ${1:-verify} in
   verify)
    "$py" -Bm unittest discover -s "$t" -v
    "$py" -Bm unittest discover -s "$t" -p offset_case.py -v
    "$py" -Bm s2r_rate.ray_run verify
    "$py" -Bm s2r_rate.ray_lever verify ;;
   *) [[ ! -e "$1" && ! -L "$1" ]] || exit 2
    "$py" -Bm s2r_rate.ray_run "$1"
    "$py" -Bm s2r_rate.ray_lever "$1" ;;
esac
