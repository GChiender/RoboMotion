#!/bin/bash
set -euo pipefail
t=$PWD/unit_tests/task_p30w_s2r_contactbias/geometry
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TMPDIR="$t"
source unit_tests/task_p30w_s2r_continuum/main/cpu.sh
dest="$t/复核_${BASHPID}"
"$py" -m s2r_contactbias.geometry_run "$dest"
"$py" "$t/addendum.py" "$dest"
diff -qr --exclude=报告.md "$dest" "$t/正式"
"$py" "$t/verify.py"
sha256sum -c "$t/SHA256SUMS"
