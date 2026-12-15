#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_reentry/view"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
[[ "${1:-verify}" == verify ]] || exit 2
sha256sum --quiet -c "$t/SHA256SUMS"
"$py" -B -m unittest discover -v -s "$t"
tmp=$(mktemp -d "$t/.replay.XXXXXXXX")
trap 'rm -r -- "$tmp"' EXIT
"$py" -Bu - "${2:-$t/../main/三维}" "$tmp/preview.html" <<'PY'
import sys
from pathlib import Path
from s2r_reentry import view
root=Path(sys.argv[1])
page=Path(sys.argv[2])
sites=view.collect(root)
print('Compared to primary grade',view.crosscheck(sites,root.parent/'核验/主组.csv'))
page.write_text(view.render(sites),encoding='utf8')
view.require(view.sha(page)=='fe63697423a21b480e790bfc1aa2af004e86b236ead6472abad63b0b883bd1fb','generated file changed')
print('verified bytes',page.stat().st_size,view.sha(page))
PY
node "$t/check.cjs" "$tmp/preview.html"
echo MATCH view
