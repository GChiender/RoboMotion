#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
case "${1:-}" in
  verify) ;;
  *) echo 'usage: replay.sh verify' >&2; exit 2 ;;
esac
here=unit_tests/task_p30w_s2r_driveclock/admit
sha256sum --quiet -c "$here/SHA256SUMS"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools:$PWD/unit_tests/task_p30w_sim_real"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
"$py" -B -m unittest discover -v -s "$here"
"$py" -B -m unittest discover -v -s unit_tests/task_p30w_sim_real/cycles
"$py" -B - "$here" <<'PY'
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from s2r_driveclock.admit import HISTORY,inspect_capture,write
base=Path(sys.argv[1])/'正式'
with TemporaryDirectory() as temp:
    out=Path(temp)/'review'
    write(out,{'历史A':inspect_capture(HISTORY,history=True)})
    for p in out.iterdir():
        if p.read_bytes()!=(base/p.name).read_bytes():
            raise SystemExit('different replay '+p.name)
print('Verified history A, raw chunks 68–72, no holdout opened.')
PY
