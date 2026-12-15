#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_jointpatrol/view"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
[[ "${1:-verify}" == verify ]] || exit 2
sha256sum --quiet -c "$t/SHA256SUMS"
"$py" -B -m unittest discover -v -s "$t"
tmp=$(mktemp -d "$t/.replay.XXXXXXXX")
trap 'rm -r -- "$tmp"' EXIT
"$py" -Bu - "${2:-$t/../main}" "$tmp/page.html" "$t/正式/联合巡检.html" <<'PY'
from hashlib import sha256
from pathlib import Path
import sys
from s2r_jointpatrol import view
root, page, known = map(Path, sys.argv[1:])
html = view.render(root)
page.write_text(html, encoding='utf8')
digest = sha256(page.read_bytes()).hexdigest()
if known.exists():
    view.need(page.read_bytes() == known.read_bytes(), 'frozen page mismatch')
print('verified bytes', page.stat().st_size, digest)
PY
node "$t/check.cjs" "$tmp/page.html"
echo MATCH view
