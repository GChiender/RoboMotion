#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
t=$PWD/unit_tests/task_p30w_s2r_vantage/view
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WEBKIT_DISABLE_DMABUF_RENDERER=1
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
"$py" -B -m unittest discover -v -s "$t"
"$py" -B - "$t" <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib,sys,subprocess
t=Path(sys.argv[1])
with TemporaryDirectory(dir=t) as temp:
    out=Path(temp)
    for op in ['stage.py','build.py']:
        subprocess.run([sys.executable,'-B',t/op,out],check=True)
    data=(out/'analysis.html').read_bytes()
    sha=hashlib.sha256(data).hexdigest()
    print('sha256',sha,flush=True)
    if sha!='ffd98972984f976d9c54b7a2f7764093e295312cb5c03cf01067afa87a4ab00a':
        raise ValueError('rebuild digest')
    for w in ['1320','390']:
        subprocess.run(['/usr/bin/python3','-B',t/'gtk.py',out/'analysis.html',w,out/(w+'.png')],check=True)
        # Only emit the initial evidence. A replay cannot alter the frozen page or screenshots.
        if not (t/'SHA256SUMS').exists() and not (t/(w+'.png')).exists():
            with (t/(w+'.png')).open('xb') as f:f.write((out/(w+'.png')).read_bytes())
PY
