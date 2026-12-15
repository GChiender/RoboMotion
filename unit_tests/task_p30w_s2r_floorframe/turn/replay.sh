#!/bin/bash
# From the repository root. Fresh numerical outputs in a new subdirectory.
set -euo pipefail
t=$PWD/unit_tests/task_p30w_s2r_floorframe/turn
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
export TMPDIR="$t" PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
source unit_tests/task_p30w_s2r_continuum/main/cpu.sh
sha256sum -c "$t/SHA256SUMS"
dest="$t/复核_${BASHPID}"
"$py" -m s2r_floorframe.turn_run "$dest" 4
"$py" -m s2r_floorframe.turn_score "$dest"
"$py" -m s2r_floorframe.turn_long "$dest"
diff -qr --exclude=报告.md "$t/正式" "$dest"
"$py" "$t/verify.py"
