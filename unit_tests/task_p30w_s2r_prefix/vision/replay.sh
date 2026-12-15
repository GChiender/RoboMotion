#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d="$PWD/unit_tests/task_p30w_s2r_prefix/vision"
py="$HOME/miniconda3/envs/isaaclab/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum --quiet -c "$d/SHA256SUMS"
"$py" -B -m unittest discover -s "$d" -v
"$py" -B - "$d" "${1:-verify}" <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from s2r_prefix.vision_readout import create
assert sys.argv[2]=='verify'
prior=Path(sys.argv[1])/'正式'
with TemporaryDirectory(dir=Path(sys.argv[1])) as d:
    copy=Path(d)/'复算'
    create(copy)
    assert {p.name for p in copy.iterdir()}=={p.name for p in prior.iterdir() if p.suffix in {'.csv','.json'}}
    for p in copy.iterdir():
        assert p.read_bytes()==(prior/p.name).read_bytes(),p.name
    print("MATCH vision")
PY
