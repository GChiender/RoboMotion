#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 WEBKIT_DISABLE_DMABUF_RENDERER=1
d="$PWD/unit_tests/task_p30w_s2r_impact/view"
root=${1:-"$d/../main"}
"$HOME/miniconda3/envs/p30-sim2sim/bin/python" -B -m unittest discover -v -s "$d"
for width in 1320 390;do
  /usr/bin/python3 -B "$d/webkit_check.py" "$root" "$width"
done
