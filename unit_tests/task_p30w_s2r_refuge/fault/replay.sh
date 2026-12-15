#!/usr/bin/env bash
set -euo pipefail
t=$(cd "$(dirname "$0")" && pwd)
cd "$t/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
sha256sum --quiet -c "$t/SHA256SUMS"
"$py" -B -m unittest discover -s "$t" -v
"$py" -B -m unittest discover -s unit_tests/task_p30w_s2r_async/main -p test_lease.py -v
"$py" -B -m unittest discover -s unit_tests/task_p30w_s2r_recovery/main -p test_delivery.py -v
"$py" -B - "$t" "${1:---audit}" <<'PY'
import sys,tempfile
from pathlib import Path
from s2r_refuge.fault_runs import run
from s2r_refuge.fault_audit import score,sha,require
t=Path(sys.argv[1])
source=t/'正式'
require(sys.argv[2] in ('--audit','--rerun'),'expected --audit or --rerun')
with tempfile.TemporaryDirectory(dir=t) as folder:
    tmp=Path(folder)
    raw=source
    if sys.argv[2]=='--rerun':
        raw=tmp/'new'
        run(raw)
        for path in raw.rglob('*.npz'):
            require(sha(path)==sha(source/path.relative_to(raw)),str(path))
        print('verified new raw npz',len(list(raw.rglob('*.npz'))))
    require(score(raw,tmp),'fault audit')
    for name in ['时序.csv','故障.csv','汇总.json']:
        require(sha(tmp/name)==sha(source/name),name)
        print('verified',name)
PY
