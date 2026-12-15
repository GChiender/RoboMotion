#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
b="$PWD/unit_tests/task_p30w_s2r_impact/main"
root=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/突现制动01
tmp=$(mktemp -d)
echo "$tmp"
case "${1:-review}" in
 review)
   "$py" -Bu -m s2r_impact.clearance "$root" "$tmp/预警提前量.html"
   "$py" -Bu -m s2r_impact.rotation "$root" "$tmp/提前量归因.csv"
   cmp "$b/预警提前量.html" "$tmp/预警提前量.html"
   cmp "$b/提前量归因.csv" "$tmp/提前量归因.csv"
   echo 'MATCH review' ;;
 inventory)
   "$py" -Bu -m s2r_impact.objects "$tmp/备份目录.sqlite3"
   "$py" -B - "$b" "$tmp" <<'PY'
import sqlite3,sys,json
from pathlib import Path
a,b=map(Path,sys.argv[1:])
def record(p):
    d=json.loads((p/'备份目录.json').read_text())
    d.pop('sha256')
    return d
if record(a)!=record(b):raise SystemExit('queue differs from the frozen snapshot')
with sqlite3.connect((a/'备份目录.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
    db.execute('attach database ? as again',((b/'备份目录.sqlite3').as_uri()+'?mode=ro',))
    for name in ('batches','used','objects'):
        for f,t in (('main','again'),('again','main')):
            if db.execute(f'select * from {f}.{name} except select * from {t}.{name} limit 1').fetchone():
                raise SystemExit('changed '+name)
print('MATCH inventory')
PY
 ;;
 *) echo 'derived.sh review | inventory' >&2;exit 2 ;;
esac
