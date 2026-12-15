#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d="$PWD/unit_tests/task_p30w_s2r_pivot/view"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
sha256sum --quiet -c "$d/SHA256SUMS"
"$py" -B -m unittest discover -v -s "$d"
"$py" -B - "$d" "${1:-verify}" <<'PY'
from pathlib import Path
from s2r_pivot.view import render
import sys
if sys.argv[2]!='verify':raise ValueError('usage: replay.sh verify')
d=Path(sys.argv[1])
if render(d.parent/'main/分轴').encode('utf-8')!=(d/'正式/余转对照.html').read_bytes():
    raise ValueError('HTML mismatch')
print('MATCH view')
PY
node "$d/check.cjs" "$d/正式/余转对照.html"
