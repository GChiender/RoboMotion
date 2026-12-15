#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/../../.."
b="$PWD/unit_tests/task_p30w_s2r_watch/chart"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" WEBKIT_DISABLE_DMABUF_RENDERER=1
for width in 1320 390; do
 /usr/bin/python3 -B "$b/gtk.py" "$b/../main" "$width" "$b/$width.png"
done
