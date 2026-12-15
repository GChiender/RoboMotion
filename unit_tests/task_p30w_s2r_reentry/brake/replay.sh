#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_reentry/brake"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
case "${1:-verify}" in verify|simulate) ;; *) exit 2;; esac
sha256sum --quiet -c "$t/SHA256SUMS"
"$py" -B -m unittest discover -v -s "$t"
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
"$py" -Bu - "$t" "$tmp" "${1:-verify}" "${2:-5}" <<'PY'
from pathlib import Path
import sys, shutil
from s2r_reentry import brake,brake_extra,brake_score,brake_all
base,tmp=map(Path,sys.argv[1:3])
simulate=sys.argv[3]=='simulate'
workers=int(sys.argv[4])
brake.require(1<=workers<=10,'workers')
pilot=base/'三维'
more=base/'扩展/三维'
out=tmp/'正式'
if simulate or not pilot.exists():
    pilot=tmp/'三维'
    brake.launch(pilot,min(5,workers))
brake_score.report(pilot,out)
brake.require(brake.sha(out/'回执.json')==brake_extra.LOCK,'different pilot')
if pilot.parent==tmp:
    (tmp/'扩展').mkdir()
    shutil.copyfile(base/'扩展/plan.md',tmp/'扩展/plan.md')
    brake_extra.ROOT=tmp
if simulate or not more.exists():
    more=tmp/'扩展/三维'
    more.parent.mkdir(exist_ok=True)
    brake_extra.launch(more,workers)
brake_all.report(pilot,more,out,workers)
PY
diff -qr -x '报告.md' "$t/正式" "$tmp/正式"
echo MATCH brake
