#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d="$PWD/unit_tests/task_p30w_s2r_detour/kit"
"$HOME/miniconda3/envs/p30-sim2sim/bin/python" -Bu - "$d" <<'PY'
import os,sys,tempfile
from pathlib import Path
from s2r_detour import kit_freeze as package
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:3])
sys.path.insert(0,str(Path(package.__file__).parent))
from kit_seed import verify
d=Path(sys.argv[1])
with tempfile.TemporaryDirectory(dir=d/'local') as temp:
    generated=Path(temp)
    package.conda(generated)
    package.wheels(generated)
    package.sources(generated)
    data=verify(generated)
    if data!=verify(d/'local'):raise ValueError('different local inventory')
    print('MATCH regenerated')
PY
