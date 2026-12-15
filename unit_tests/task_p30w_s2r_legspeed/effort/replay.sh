#!/bin/bash
# Offline, from repository root, new output only, use 1 to 4 workers.
set -euo pipefail
t=$PWD/unit_tests/task_p30w_s2r_legspeed/effort
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
export TMPDIR="$t" PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
source unit_tests/task_p30w_s2r_continuum/main/cpu.sh
sha256sum -c "$t/SHA256SUMS"
dest="$t/复核_${BASHPID}"
"$py" -B -m s2r_legspeed.effort_run "$dest" "${1:-4}"
diff -qr --exclude=报告.md "$t/正式" "$dest"
"$py" -B "$t/verify.py"
