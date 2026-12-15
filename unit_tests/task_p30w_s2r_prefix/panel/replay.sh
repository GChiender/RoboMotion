#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d="$PWD/unit_tests/task_p30w_s2r_prefix/panel"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
sha256sum --quiet -c "$d/SHA256SUMS"
"$py" -B -m unittest discover -v -s "$d"
"$py" -B - "$d" "${1:-verify}" <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from s2r_prefix.panel import render
import sys,subprocess
d=Path(sys.argv[1])
src=d.parent/'main/复算' if sys.argv[2]=='verify' else Path(sys.argv[2])
page=render(src)
if page.encode()!=(d/'初态对照.html').read_bytes():raise ValueError('page changed')
with TemporaryDirectory(dir=d) as tmp:
    out=Path(tmp)/'trial.html'
    out.write_text(page)
    for width in ('390','1320'):
        subprocess.run(['/usr/bin/python3','-B',d/'gtk.py',out,width,Path(tmp)/(width+'.png')],check=True)
print('MATCH panel')
PY
