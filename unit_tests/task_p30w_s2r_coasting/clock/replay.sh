#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d="$PWD/unit_tests/task_p30w_s2r_coasting/clock"
sim="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_CACHE_DISABLE=1 NUMEXPR_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
sha256sum --quiet -c "$d/SHA256SUMS"
"$sim" -B -m unittest discover -v -s "$d"
"$sim" -B -m unittest discover -v -s unit_tests/task_p30w_s2r_coasting/vision
"$sim" -B - "$d" <<'PY'
import os
import subprocess
import sys
import tempfile
from pathlib import Path
d=Path(sys.argv[1])
ref=d/'正式'
with tempfile.TemporaryDirectory(dir=d) as tmp:
    os.environ.update(TMPDIR=tmp, MPLCONFIGDIR=tmp, YOLO_CONFIG_DIR=tmp)
    out=Path(tmp)/'result'
    subprocess.run([sys.executable,'-B','-m','s2r_coasting.clock_compare',out],check=True)
    for name in ['统计.json','时效.csv','风险.csv','候选拍.csv','边沿.csv','正对照.csv','图内复核.csv','判定.npz','双速率复验.md']:
        if (out/name).read_bytes()!=(ref/name).read_bytes():raise ValueError(name)
    print('MATCH 9 products, 8 clocks, strict mask, 672 graph pairs, synthetic controls.',flush=True)
PY
