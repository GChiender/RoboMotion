#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
v="$PWD/unit_tests/task_p30w_s2r_lookahead/window"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
py="$HOME/miniconda3/envs/isaaclab/bin/python"
sha256sum --quiet -c "$v/SHA256SUMS"
"$py" -B -m unittest discover -v -s "$v"
"$py" -B -m unittest discover -v -s "$v/../optic"
"$py" -Bu - "$v" "${1:-}" <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess,sys
from s2r_lookahead import window
folder=Path(sys.argv[1])
page=window.render(folder.parent)
for p in [folder/'窗口复盘.html']+([Path(sys.argv[2])] if sys.argv[2] else []):
    if page.encode()!=p.read_bytes():raise ValueError('page changed')
with TemporaryDirectory(dir=folder) as tmp:
    trial=Path(tmp)/'trial.html'
    trial.write_text(page)
    for width in ('1320','390'):
        subprocess.run(['/usr/bin/python3','-B',folder/'gtk.py',trial,width,Path(tmp)/(width+'.png')],check=True)
print('Matched frozen page and passed 2 offline WebKit tests.')
PY
