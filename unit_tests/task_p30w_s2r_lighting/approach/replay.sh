#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d="$PWD/unit_tests/task_p30w_s2r_lighting/approach"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OPENCV_OPENCL_RUNTIME=disabled
[[ "${1:-verify}" == verify ]] || exit 2
sha256sum --quiet -c "$d/SHA256SUMS"
"$py" -B -m unittest discover -s "$d" -v
"$py" -B - "$d" <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from s2r_lighting.approach_run import main
import sys
home=Path(sys.argv[1])
with TemporaryDirectory(dir=home) as temp:
    out=Path(temp)/'复跑'
    main(out)
    prior=home/'正式'
    if {x.name for x in prior.iterdir() if x.suffix in {'.csv','.json'}}!={x.name for x in out.iterdir()}:
        raise ValueError('files')
    for x in out.iterdir():
        if (prior/x.name).read_bytes()!=x.read_bytes():
            raise ValueError('replay mismatch '+x.name)
print('MATCH approach')
PY
