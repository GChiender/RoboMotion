#!/usr/bin/env bash
set -eu
base="$(cd "$(dirname "$0")" && pwd)"
cd "$base/../../.."
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
taskset -pc 28-31 $$ >/dev/null
"$HOME/miniconda3/envs/p30-sim2sim/bin/python" -B - "$base/正式" <<'PY'
from s2r_impact import archive_local
from s2r_frontier.bundle import table
import pathlib,sqlite3,sys
db=sqlite3.connect(':memory:')
files=sorted(pathlib.Path(sys.argv[1]).iterdir())
assert len(files)==24
for i,f in enumerate(files):
    assert f.suffix in ('.md','.json','.csv') and f.stat().st_size>0
    archive_local.b.inspect_sim(f)
    if f.suffix=='.csv':table(db,f,'sync_'+str(i))
    print('verified',f.name)
print('local inspection',len(files))
PY
