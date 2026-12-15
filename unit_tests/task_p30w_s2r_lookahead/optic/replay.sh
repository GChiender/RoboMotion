#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d="$PWD/unit_tests/task_p30w_s2r_lookahead/optic"
gpu="$HOME/miniconda3/envs/isaaclab/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_CACHE_DISABLE=1 NUMEXPR_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
sha256sum --quiet -c "$d/SHA256SUMS"
"$gpu" -B -m unittest discover -v -s "$d"
"$gpu" -B -m unittest discover -v -s unit_tests/task_p30w_s2r_sweep/eyes
"$gpu" -B - "$d" "$gpu" "$@" <<'PY'
import os
import subprocess
import sys
import tempfile
from pathlib import Path
d=Path(sys.argv[1])
ref=d/'正式'
with tempfile.TemporaryDirectory(dir=d) as tmp:
    os.environ.update(TMPDIR=tmp, MPLCONFIGDIR=tmp, YOLO_CONFIG_DIR=tmp)
    def run(src,out):
        subprocess.run([sys.executable,'-B','-m','s2r_lookahead.optic_score',src,out],check=True)
    out=Path(tmp)
    run(ref,out)
    for name in ['核验.json','逐对.csv','停后窗口.csv','标注帧.csv','故障.csv','分段.csv','所见与净空.md']:
        if (out/name).read_bytes()!=(ref/name).read_bytes():raise ValueError(name)
    print('MATCH seven outputs, D 5301 pairs, C 126 labelled views.',flush=True)
    if len(sys.argv)>3:
        if sys.argv[3:]!=['--gpu']:raise SystemExit('optional --gpu')
        cpus=os.sched_getaffinity(0)
        os.sched_setaffinity(0,{2,6,10,14} if {2,6,10,14}<=cpus else set(sorted(cpus)[:4]))
        dest=Path(tempfile.mkdtemp(prefix='复跑_',dir=d))
        print('New GPU output',dest,flush=True)
        subprocess.run([sys.argv[2],'-Bu','-m','s2r_lookahead.optic_gpu',dest/'识别'],check=True)
        subprocess.run([sys.argv[2],'-Bu','-m','s2r_lookahead.optic_pixels',dest],check=True)
        run(dest,dest)
PY
