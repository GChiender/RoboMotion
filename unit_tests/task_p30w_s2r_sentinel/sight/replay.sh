#!/usr/bin/env bash
set -euo pipefail
t=$(cd "$(dirname "$0")" && pwd)
cd "$t/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
py=${SIGHT_PYTHON:-$HOME/miniconda3/envs/p30-sim2sim/bin/python}
sha256sum --check --quiet "$t/SHA256SUMS"
"$py" -B -m unittest discover -s "$t" -v
"$py" -B -m unittest discover -s unit_tests/task_p30w_s2r_vantage/main -p test_world.py -v
"$py" -B -m unittest discover -s unit_tests/task_p30w_s2r_detour/main -p test_approach.py -v
"$py" -B - "$t" <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from s2r_sentinel.sight_maps import build, sha
from s2r_sentinel.sight_reach import compare
import sys
base = Path(sys.argv[1])
with TemporaryDirectory(dir=base) as directory:
    dest = Path(directory)
    build(dest)
    compare(dest)
    files = sorted(p.name for p in dest.iterdir())
    expected = sorted(p.name for p in (base/'正式').iterdir() if p.suffix in ('.csv','.json'))
    if files != expected or len(files)!=6:
        raise RuntimeError('output set changed')
    for name in files:
        if sha(dest/name)!=sha(base/'正式'/name):
            raise RuntimeError(name+' changed')
        print('verified',name)
PY
