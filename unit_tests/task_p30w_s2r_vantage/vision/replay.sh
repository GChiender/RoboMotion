#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
v="$PWD/unit_tests/task_p30w_s2r_vantage/vision"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
if [[ -f "$v/SHA256SUMS" ]];then sha256sum --quiet -c "$v/SHA256SUMS"; fi
"$py" -B -m unittest discover -s "$v" -v
"$py" -B - "$v" <<'PY'
from pathlib import Path
import sys,tempfile,hashlib
from s2r_vantage.vision_run import run
v=Path(sys.argv[1])
def entries(p):
    return {x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in p.iterdir() if x.suffix in {'.csv','.json'}}
with tempfile.TemporaryDirectory(dir=v)as root:
    p=Path(root)/'output'
    run(p)
    if entries(p)!=entries(v/'正式'):raise ValueError('outputs changed')
print('MATCH',len(entries(v/'正式')))
PY
