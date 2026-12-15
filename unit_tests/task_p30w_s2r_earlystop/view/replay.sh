#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_earlystop/view"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
[[ "${1:-verify}" == verify ]] || exit 2
sha256sum --quiet -c "$t/SHA256SUMS"
"$py" -B -m unittest discover -v -s "$t"
tmp=$(mktemp -d "$t/.replay.XXXXXXXX")
trap 'rm -r -- "$tmp"' EXIT
"$py" -Bu - "${2:-$t/../main}" "$tmp/preview.html" "$tmp/restore" <<'PY'
from hashlib import sha256
from pathlib import Path
import sys
from s2r_earlystop import view
root,page,restored = map(Path, sys.argv[1:])
root=root.resolve()
html=view.render(root)
page.write_text(html,encoding='utf8')
digest=sha256(page.read_bytes()).hexdigest()
view.require(digest=='1532bdb19c0550ad09699138dedb78c3c422a70a29390070c6a76cf57fa941c4','render changed')
turn=(root if (root/'turn').is_dir() else root.parent)/'turn/正式'
restored.mkdir()
(restored/'面板').symlink_to(root/'面板',target_is_directory=True)
(restored/'turn').symlink_to(turn.parent,target_is_directory=True)
view.require(html==view.render(restored)==view.render(root,turn),'restore mismatch')
print('verified bytes',page.stat().st_size,digest)
PY
node "$t/check.cjs" "$tmp/preview.html"
echo MATCH view
