#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py=$HOME/miniconda3/envs/isaaclab/bin/python
base="$PWD/unit_tests/task_p30w_s2r_visibility/stamp"
if [ "${1:-verify}" = build ]; then
    dest="$base/正式"
else
    dest=$(mktemp -d "$base/replay.XXXXXXXX")/outputs
fi
echo "$dest"
"$py" -Bu -m s2r_visibility.stamp_data "$dest"
"$py" -Bu -m s2r_visibility.stamp_score "$dest" "$dest"
"$py" -Bu -m s2r_visibility.stamp_pairs "$dest"
"$py" -Bu -m s2r_visibility.stamp_both "$dest"
"$py" -Bu -m s2r_visibility.stamp_check "$dest"
if [[ $dest != "$base/正式" ]]; then
    for name in "$dest"/*;do
        cmp "$name" "$base/正式/$(basename "$name")"
    done
    echo MATCH
fi
