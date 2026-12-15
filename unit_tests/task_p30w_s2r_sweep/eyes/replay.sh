#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d="$PWD/unit_tests/task_p30w_s2r_sweep/eyes"
py="$HOME/miniconda3/envs/isaaclab/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_CACHE_DISABLE=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
sha256sum --quiet -c "$d/SHA256SUMS"
"$py" -B -m unittest discover -v -s "$d"
"$py" -B -m unittest discover -v -s unit_tests/task_p30w_s2r_recheck/rgb
"$py" -B -m unittest discover -v -s unit_tests/task_p30w_s2r_recheck/rgb/live
"$py" -B - "$d" "$@" <<'PY'
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from s2r_sweep.eyes import HISTORY,run
d=Path(sys.argv[1])
ref=d/'正式'
with tempfile.TemporaryDirectory(dir=d) as tmp:
    os.environ.update(TMPDIR=tmp, MPLCONFIGDIR=tmp, YOLO_CONFIG_DIR=tmp)
    run(ref,Path(tmp))
    for name in ['核对.json','帧.csv','标签.csv','任务.csv','结论.md']:
        if (Path(tmp)/name).read_bytes()!=(ref/name).read_bytes():raise ValueError(name)
    print('MATCH per-frame latency, labels, timing stress, report and 400 task rows.',flush=True)
    if len(sys.argv)>2:
        if sys.argv[2:]!=['--gpu']:raise SystemExit('optional --gpu')
        cpus=os.sched_getaffinity(0)
        os.sched_setaffinity(0,{15,17,19} if {15,17,19}<=cpus else set(sorted(cpus)[:3]))
        dest=Path(tempfile.mkdtemp(prefix='复跑_',dir=d))
        print('New GPU timing output',dest,flush=True)
        for name,source,out in [('rgb_delivery',HISTORY/'实录巡检01','复测'),('rgb_live',HISTORY,'实速')]:
            subprocess.run([sys.executable,'-B','-m','s2r_recheck.'+name,source,dest/out],check=True)
        run(dest,dest)
PY
