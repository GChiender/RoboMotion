#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d="$PWD/unit_tests/task_p30w_s2r_coasting/vision"
sim="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
gpu="$HOME/miniconda3/envs/isaaclab/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_CACHE_DISABLE=1 NUMEXPR_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
sha256sum --quiet -c "$d/SHA256SUMS"
"$sim" -B -m unittest discover -v -s "$d"
"$sim" -B -m unittest discover -v -s unit_tests/task_p30w_s2r_coast/fresh
"$sim" -B - "$d" "$gpu" "$@" <<'PY'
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
        subprocess.run([sys.executable,'-B','-m','s2r_coasting.vision_score',src,out],check=True)
    out=Path(tmp)/'result'
    run(ref/'推理',out)
    for name in ['核验.json','汇总.csv','逐对.csv','逐拍.csv','分段.csv','恢复.csv','故障.csv','任务图.csv','相位.npz','双摄报警.md']:
        if (out/name).read_bytes()!=(ref/name).read_bytes():raise ValueError(name)
    print('MATCH ten outputs. Eight recorded runs, 20 phases and 260 fault controls.',flush=True)
    if len(sys.argv)>3:
        if sys.argv[3:]!=['--gpu']:raise SystemExit('optional --gpu')
        cpus=os.sched_getaffinity(0)
        os.sched_setaffinity(0,{2,6,10,14} if {2,6,10,14}<=cpus else set(sorted(cpus)[:4]))
        dest=Path(tempfile.mkdtemp(prefix='复跑_',dir=d))
        print('New GPU timing output',dest,flush=True)
        subprocess.run([sys.argv[2],'-Bu','-m','s2r_coasting.vision_gpu',dest/'推理'],check=True)
        run(dest/'推理',dest)
PY
