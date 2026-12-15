#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_passage/optics"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
sha256sum --quiet -c "$t/SHA256SUMS"
"$py" -B -m unittest discover -v -s "$t"
"$py" -B - "$t" <<'PY'
import tempfile,subprocess,sys
from pathlib import Path
t=Path(sys.argv[1])
with tempfile.TemporaryDirectory(dir=t) as out:
    subprocess.run([sys.executable,'-B',t/'check.py',out],check=True)
    for name in ['汇总.json','遮挡复验.csv','示例.npz']:
        if (Path(out)/name).read_bytes()!=(t/'正式'/name).read_bytes():raise ValueError(name)
    print('MATCH 58176 RGB pairs, 576 groups, body visibility, summary and samples')
PY
