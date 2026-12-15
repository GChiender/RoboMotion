#!/usr/bin/env bash
set -euo pipefail
src="${1:-}"
if [[ -n "$src" ]]; then src="$(realpath -- "$src")"; fi
cd "$(dirname "$0")/../../.."
a=unit_tests/task_p30w_s2r_sweep/view
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
sha256sum --quiet -c "$a/SHA256SUMS"
"$py" -B -m unittest discover -v -s "$a"
"$py" -B -m unittest discover -v -s unit_tests/task_p30w_s2r_sweep/atlas
"$py" - "${src:-$a/../main}" "$a/巡检复盘.html" <<'PY'
from pathlib import Path
from hashlib import sha256
from s2r_sweep.tracks import render
import sys
html=render(Path(sys.argv[1])).encode()
if html!=Path(sys.argv[2]).read_bytes():
    raise ValueError('HTML mismatch')
print('HTML 逐字节相同',len(html),sha256(html).hexdigest())
PY
tmp="$(mktemp -d "$PWD/$a/.repeat.XXXXXXXX")"
printf '新截图目录 %s\n' "$tmp"
for w in 1320 390;do
    /usr/bin/python3 "$a/check_webkit.py" "$a/巡检复盘.html" "$w" "$tmp/map$w.png"
done
echo "两个视口通过交互检查"
