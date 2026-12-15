#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_visibility/scene"
py="$HOME/miniconda3/envs/isaaclab/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
tmp=$(mktemp -d "$t/replay.XXXXXXXX")
echo "$tmp"
case "${1:-check}" in
 check) path="$t/正式/提取.json" ;;
 gpu) path="$tmp/提取.json"; "$py" -Bu -m s2r_visibility.scene_replay "$path" ;;
 *) exit 2;;
esac
"$py" -Bu -m s2r_visibility.scene_windows "$tmp"
"$py" -Bu -m s2r_visibility.scene_compare "$path" "$tmp"
"$py" -Bu -m s2r_visibility.scene_verify "$tmp"
for p in "$tmp"/*;do cmp "$p" "$t/正式/$(basename "$p")";done
echo MATCH
