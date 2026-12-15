#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d="$PWD/unit_tests/task_p30w_s2r_coast/fresh"
py="$HOME/miniconda3/envs/isaaclab/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_CACHE_DISABLE=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
sha256sum --quiet -c "$d/SHA256SUMS"
"$py" -B -m unittest discover -v -s "$d"
"$py" -B -m unittest discover -v -s unit_tests/task_p30w_s2r_sweep/eyes
"$py" -B -m unittest discover -v -s unit_tests/task_p30w_s2r_recheck/rgb/live
"$py" -B - "$d" "$@" <<'PY'
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from s2r_coast.fresh_audit import run
d=Path(sys.argv[1])
ref=d/'正式'
with tempfile.TemporaryDirectory(dir=d) as tmp:
    os.environ.update(TMPDIR=tmp, MPLCONFIGDIR=tmp, YOLO_CONFIG_DIR=tmp)
    run(ref/'耗时',Path(tmp))
    for name in ['核验.json','汇总.csv','逐对.csv','时标反例.csv','故障.csv','恢复.csv','每毫秒.npz','时效与恢复.md']:
        if (Path(tmp)/name).read_bytes()!=(ref/name).read_bytes():raise ValueError(name)
    print('MATCH all 8 products, 4 measured arms, 6 cost replays, gates and timing evidence.',flush=True)
    if len(sys.argv)>2:
        if sys.argv[2:]!=['--gpu']:raise SystemExit('optional --gpu')
        cpus=os.sched_getaffinity(0)
        os.sched_setaffinity(0,{2,6,10,14} if {2,6,10,14}<=cpus else set(sorted(cpus)[:4]))
        dest=Path(tempfile.mkdtemp(prefix='复跑_',dir=d))
        print('New GPU timing output',dest,flush=True)
        subprocess.run([sys.executable,'-Bu','-m','s2r_coast.fresh',dest/'耗时'],check=True)
        run(dest/'耗时',dest)
PY
