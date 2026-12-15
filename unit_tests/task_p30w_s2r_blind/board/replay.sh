#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
export WEBKIT_DISABLE_DMABUF_RENDERER=1 PYTHONDONTWRITEBYTECODE=1
b="$PWD/unit_tests/task_p30w_s2r_blind/board"
r=${1:-$b/../main}
test -f "$r/核验/时序.csv"
o=$(mktemp -d "$b/render.XXXXXXXX")
echo "$o"
for width in 1320 390; do
    /usr/bin/python3 -B "$b/gtk.py" "$r" "$width" "$o/$width.png"
done
