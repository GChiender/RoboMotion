#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
a=unit_tests/task_p30w_s2r_coast/lead
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
sha256sum --quiet -c "$a/SHA256SUMS"
"$py" -B -m unittest discover -v -s "$a"
"$py" -B -m unittest discover -v -s unit_tests/task_p30w_s2r_sweep/envelope
"$py" -B -m s2r_coast.lead_check "$a/正式"
"$py" -Bu - "$a" "${1:-score}" "${2:-6}" <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from s2r_coast import lead,lead_score,lead_check
a=Path(sys.argv[1]).resolve()
mode=sys.argv[2]
if mode not in ('score','simulate'):
    raise ValueError('score or simulate')
with TemporaryDirectory(prefix='.repeat-',dir=a) as tmp:
    dest=Path(tmp)
    raw=a/'实录'
    if mode=='simulate':
        raw=dest/'实验'
        lead.launch(raw,int(sys.argv[3]))
    out=dest/'复算'
    lead_score.run(raw,out)
    print('checked',lead_check.verify(out))
    for p in out.iterdir():
        if p.read_bytes()!=(a/'正式'/p.name).read_bytes():
            raise ValueError('different '+p.name)
    print(mode,'6 文件逐字节一致')
PY
