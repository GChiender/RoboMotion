#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_prefix/panel"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
sha256sum --quiet -c "$t/SHA256SUMS"
"$py" -B - "$t" "${1:?Specify a new subdirectory name}" <<'PY'
from s2r_prefix.panel import render
from pathlib import Path
import sys, subprocess
t=Path(sys.argv[1])
d=t/sys.argv[2]
if d.parent!=t or d.name in ('.','..'):raise ValueError('destination')
d.mkdir()
p=d/'初态对照.html'
p.write_text(render(t.parent/'main/复算'))
for w in ('1320','390'):
    for arg in ['','table']:
        subprocess.run(['/usr/bin/python3','-B',t/'gtk.py',p,w,d/(arg+w+'.png')]+([arg] if arg else []),check=True)
PY
