#!/usr/bin/env bash
set -euo pipefail
t=$(cd "$(dirname "$0")" && pwd)
cd "$t/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
sha256sum --quiet -c "$t/SHA256SUMS"
"$py" -B -m unittest discover -s "$t" -v
"$py" -B -m unittest discover -s unit_tests/task_p30w_s2r_vantage/main -v
"$py" -B - "$t" <<'PY'
import sys,tempfile
from pathlib import Path
from s2r_refuge.layout_bank import export,sha,require
from s2r_refuge.layout_verify import verify
t=Path(sys.argv[1])
with tempfile.TemporaryDirectory(dir=t) as folder:
    tmp=Path(folder)
    export(tmp)
    verify(tmp)
    require(len(list(tmp.iterdir()))==7,'files')
    for f in tmp.iterdir():
        require(sha(t/'正式'/f.name)==sha(f),f.name)
        print('verified',f.name)
PY
