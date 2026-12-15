#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_sentinel/camera"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
work=${1:-$HOME/Workspace/RoboDog}
"$py" -B -m unittest discover -s "$t"
target=$(mktemp -d "$t/.replay.XXXXXXXX")
trap 'rm -f "$target"/{亮度.json,历史周期对照.json,双路相位.csv,来源.json,统计.csv,逐帧.csv}; rmdir "$target"' EXIT
"$py" -B -m s2r_sentinel.camera_phase "$work" "$target"
"$py" -B -m s2r_sentinel.camera_cadence "$target"
"$py" -B -m s2r_sentinel.camera_pixels "$work" "$target"
for file in "$t"/正式/*.{csv,json}; do
    cmp "$file" "$target/$(basename "$file")"
    echo "复核通过 $(basename "$file")"
done
