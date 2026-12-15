#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
[[ "${1:-verify}" == verify ]] || exit 2
d=unit_tests/task_p30w_s2r_stride/view
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
if test -f "$d/SHA256SUMS";then sha256sum --quiet -c "$d/SHA256SUMS";fi
"$py" -B -m unittest discover -v -s "$d"
"$py" -I -B - "$d" <<'PY'
import tempfile,sys,shutil,importlib.util
from pathlib import Path
target=Path(sys.argv[1])
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    src=root/'view.py'
    shutil.copy('Tools/p30w_motion/s2r_stride/view.py',src)
    for name in ('中断.csv','代次.csv'):
        shutil.copy(target.parent/'resume/正式'/name,root)
    spec=importlib.util.spec_from_file_location('view',src)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    raw=module.render(root,target.parents[1]/'task_p30w_s2r_response/main/巡检.sqlite3')
    assert raw.encode('utf-8')==(target/'正式/巡检恢复.html').read_bytes()
print('MATCH view')
PY
node "$d/check.cjs" "$d/正式/巡检恢复.html"
