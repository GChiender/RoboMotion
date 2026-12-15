#!/usr/bin/env bash
# Rerun numerical files without overwriting the reference.
set -eu
base="$(cd "$(dirname "$0")" && pwd)"
cd "$base/../../.."
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
taskset -pc 28-31 $$ >/dev/null
"$HOME/miniconda3/envs/isaaclab/bin/python" -B - "$base" <<'PY'
import sys,pathlib,tempfile,subprocess
from platform import python_version
import cv2,scipy,numpy
print(python_version(),cv2.__version__,scipy.__version__,numpy.__version__,flush=True)
base=pathlib.Path(sys.argv[1])
with tempfile.TemporaryDirectory(dir=base) as temp:
    d=pathlib.Path(temp)/'new'
    for step in [('run','train'),('run','replay'),('pose',),('peak',)]:
        subprocess.run([sys.executable,'-Bum','s2r_mapshift.sync_'+step[0],*step[1:],str(d)],check=True)
    ref=base/'正式'
    files={f.name for f in ref.iterdir() if f.suffix in ('.json','.csv')}
    assert files=={f.name for f in d.iterdir()} and len(files)==23
    for name in sorted(files):
        assert (ref/name).read_bytes()==(d/name).read_bytes(),name
        print('matched',name)
    print('reproducible',len(files))
PY
