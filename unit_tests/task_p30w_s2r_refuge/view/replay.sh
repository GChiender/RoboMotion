#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
v="$PWD/unit_tests/task_p30w_s2r_refuge/view"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
"$HOME/miniconda3/envs/p30-sim2sim/bin/python" -B - "$v" "${1:-}" <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess,sys
from s2r_refuge.view import render
v=Path(sys.argv[1])
root=v.parent/"main"
page=render(root)
assert page==render(root) and str(root.resolve()) not in page and "http:" not in page and "https:" not in page
with TemporaryDirectory(dir=v) as folder:
    trial=Path(folder)/"trial.html"
    trial.write_text(page,encoding="utf-8")
    for width in ("1320","390"):
        output=(v if sys.argv[2]=="keep" else Path(folder))/(width+".png")
        subprocess.run(["/usr/bin/python3",v/"gtk.py",trial,width,output],check=True)
PY
