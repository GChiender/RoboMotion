#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
f="$PWD/unit_tests/task_p30w_s2r_jointpatrol/frames"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OPENCV_OPENCL_RUNTIME=disabled
[[ "${1:-verify}" == verify ]] || exit 2
sha256sum --quiet -c "$f/SHA256SUMS"
"$py" -B -m unittest discover -s "$f" -v
"$py" -B - "$f" <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from s2r_jointpatrol.frame_audit import main
import sys
home=Path(sys.argv[1])
with TemporaryDirectory(dir=home) as tmp:
    out=Path(tmp)/'画面.csv'
    main(out)
    if (home/'正式'/out.name).read_bytes()!=out.read_bytes():
        raise ValueError('replay mismatch')
print('MATCH frames')
PY
