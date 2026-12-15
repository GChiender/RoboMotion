#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_crossing/settle"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
sha256sum --quiet -c "$t/SHA256SUMS"
"$py" -B -m unittest discover -v -s "$t"
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
root="$t/三维"
case "${1:-verify}" in
    simulate) root="$tmp/三维";;
    verify) if [[ ! -d "$root" ]];then root="$tmp/三维";fi;;
    *) exit 2;;
esac
if [[ ! -d "$root" ]];then "$py" -Bu -m s2r_crossing.settle "$root" 6;fi
"$py" -Bu -m s2r_crossing.settle_score "$root" "$tmp/run"
diff -qr -x '报告.md' "$t/正式" "$tmp/run"
echo MATCH settle
