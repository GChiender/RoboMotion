#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
v="$PWD/unit_tests/task_p30w_s2r_sentinel/view"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
temp=$(mktemp -d "$v/.check.XXXXXX")
trap 'rm -f "$temp"/{trial.html,1320.png,390.png}; rmdir "$temp"' EXIT
"$HOME/miniconda3/envs/p30-sim2sim/bin/python" -B - "$v/../main" "$temp" <<'PY'
import sys
from pathlib import Path
from s2r_sentinel.view import render
root,temp=map(Path,sys.argv[1:])
page=render(root)
assert page==render(root) and str(root.resolve()) not in page and "http:" not in page and "https:" not in page
(temp/"trial.html").write_text(page)
PY
for w in 1320 390; do
  /usr/bin/python3 "$v/gtk.py" "$temp/trial.html" "$w" "$temp/$w.png"
  if [ "${1:-}" = keep ]; then cp "$temp/$w.png" "$v/$w.png"; fi
done
