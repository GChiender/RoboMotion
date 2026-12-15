#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_vantage/timing"
p="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
d=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/盲口绕行01
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
"$p" -B - "$d" "$t" <<'PY'
from pathlib import Path
import tempfile,sys,subprocess
source,task=map(Path,sys.argv[1:])
with tempfile.TemporaryDirectory(dir=task) as d:
    temp=Path(d)/'timing'
    subprocess.run([sys.executable,'-B','-m','s2r_vantage.timing_review',source,temp],check=True)
    for name in ['配对.csv','横穿.csv','分组.csv','统计.json']:
        if (task/'正式'/name).read_bytes()!=(temp/name).read_bytes():raise ValueError(name)
subprocess.run([sys.executable,'-B',task/'projection.py',source],check=True)
print('MATCH timing')
PY
