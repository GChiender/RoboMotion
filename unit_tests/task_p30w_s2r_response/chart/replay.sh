#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")/../../.."
[ "${1:-verify}" = verify ] || exit 2
d=unit_tests/task_p30w_s2r_response/chart
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
sha256sum --quiet -c "$d/SHA256SUMS"
"$py" -B -m unittest discover -s "$d" -v
"$py" -I -B - "$d" <<'PY'
from pathlib import Path
import sys,importlib.util,tempfile,shutil
p=Path(sys.argv[1])
with tempfile.TemporaryDirectory() as d:
    root=Path(d)
    f=root/'chart.py'
    shutil.copy('Tools/p30w_motion/s2r_response/chart.py',f)
    for k in ('分解','汇总','频率'):
        shutil.copy(p.parent/'cycle/正式'/(k+'.csv'),root)
    spec=importlib.util.spec_from_file_location('standalone_chart',f)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.render(root).encode('utf-8')==(p/'正式/步频相位.html').read_bytes()
print('MATCH chart')
PY
node "$d/check.cjs" "$d/正式/步频相位.html"
