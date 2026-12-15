#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
t="$PWD/unit_tests/task_p30w_s2r_coast/fleet"
sha256sum --quiet -c "$t/SHA256SUMS"
"$py" -B - "$t" "${1:-restore}" <<'PY'
from pathlib import Path
import json,sys,tempfile
from s2r_coast import fleet,fleet_archive as a,fleet_check
t=Path(sys.argv[1])
mode=sys.argv[2]
if mode not in ('restore','simulate'):raise ValueError('restore | simulate')
r=json.loads((t/'回读.json').read_text())
with tempfile.TemporaryDirectory(dir=t) as folder:
    out=Path(folder)/'original'
    recovered=a.recover(t/'平面备份.sqlite3',out,r['sha256'])
    if (t/'整批/回执.json').exists():fleet.require(a.inventory(t)==recovered,'different local files')
    trial=Path(folder)/'replay'
    trial.mkdir()
    if mode=='simulate':
        fleet.launch(trial/'整批')
        fleet_check.audit(trial/'整批',trial/'核验')
        a.compare(out,trial)
    else:
        fleet_check.audit(out/'整批',trial/'核验')
        for name in ('汇总.json','明细.csv','对比.csv'):
            fleet.require((trial/'核验'/name).read_bytes()==(out/'核验'/name).read_bytes(),'audit')
    print('MATCH',mode,len(recovered))
PY
