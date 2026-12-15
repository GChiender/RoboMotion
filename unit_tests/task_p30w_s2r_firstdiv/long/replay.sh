#!/bin/bash
# Run offline from the repo root with one to six workers. Never overwrite the frozen outputs.
set -euo pipefail
t=$PWD/unit_tests/task_p30w_s2r_firstdiv/long
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
export TMPDIR="$t" PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
source unit_tests/task_p30w_s2r_continuum/main/cpu.sh
sha256sum -c "$t/SHA256SUMS"
dest="$t/复核_${BASHPID}"
workers=${1:-6}
"$py" -m s2r_firstdiv.long_run "$dest" "$workers"
"$py" -m s2r_firstdiv.long_supplement "$dest" "$workers"
"$py" -m s2r_firstdiv.long_score "$dest"
diff -qr --exclude=报告.md "$t/正式" "$dest"
"$py" "$t/verify.py"
