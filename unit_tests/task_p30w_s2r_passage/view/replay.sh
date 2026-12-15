#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
v="$PWD/unit_tests/task_p30w_s2r_passage/view"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
sha256sum --quiet -c "$v/SHA256SUMS"
"$py" -B -m unittest discover -v -s "$v"
"$py" -Bu - "$v" "${1:-}" "${2:-}" <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess,sys
from s2r_passage import view

folder=Path(sys.argv[1])
root=folder.parent/'main'
given=sys.argv[2]
output=sys.argv[3]
if output:
    extra=Path(output)
    extra.mkdir(exist_ok=False,parents=True)
with TemporaryDirectory(dir=folder) as tmp:
    work=Path(tmp)
    if given=='preview':
        page=(folder/'preview.html').read_text()
        print('R501 preview only')
    else:
        page=view.render(root)
        if given and page!=Path(given).read_text():raise ValueError('page changed')
        print('Full rendering checked')
    trial=work/'trial.html'
    trial.write_text(page)
    for width in ('1320','390'):
        pic=(extra if output else work)/(width+'.png')
        subprocess.run(['/usr/bin/python3','-B',folder/'gtk.py',trial,width,pic],check=True)
PY
