#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d="$PWD/unit_tests/task_p30w_s2r_stride/optics"
py="$HOME/miniconda3/envs/isaaclab/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
[[ "${1:-verify}" == verify ]] || exit 2
sha256sum --quiet -c "$d/SHA256SUMS"
"$py" -B -m unittest discover -s "$d" -v
"$py" -B - "$d" <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from s2r_stride.optics import main
import sys
home=Path(sys.argv[1])
with TemporaryDirectory(dir=home) as temp:
    out=Path(temp)/'复跑'
    main(out)
    prior=home/'正式'
    assert {x.name for x in prior.iterdir() if x.suffix in {'.csv','.json'}}=={x.name for x in out.iterdir()}
    for x in out.iterdir():assert (prior/x.name).read_bytes()==x.read_bytes(),x.name
print('MATCH optics')
PY
