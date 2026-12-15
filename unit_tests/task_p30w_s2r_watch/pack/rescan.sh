#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
t="$PWD/unit_tests/task_p30w_s2r_watch/pack"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -Bu - "$t" <<'PY'
from s2r_watch import pack_scan,pack_inventory
from pathlib import Path
import sys,os,tempfile
t=Path(sys.argv[1])
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:3])
with tempfile.TemporaryDirectory(dir=t) as raw:
    tmp=Path(raw)
    probe=tmp/'probe'
    pack_scan.trace(probe)
    opened=pack_scan.successful(probe/'out')
    output=tmp/'inventory'
    output.mkdir()
    pack_inventory.collect(opened,output,output/'local.tar')
    pack_inventory.runtime(opened,output)
    for name in ['直接依赖.csv','包版本.csv','运行文件.csv','local.tar']:
        expected=(t/('local' if name=='local.tar' else '正式')/name)
        pack_scan.require(pack_scan.sha(output/name)==pack_scan.sha(expected),'changed file '+name)
    print('MATCH inputs')
PY
