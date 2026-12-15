#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
u=unit_tests/task_p30w_s2r_response/drive
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false HF_HUB_OFFLINE=1
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
[[ ${1:-verify} == verify ]] || exit 2
sha256sum --quiet -c "$u/SHA256SUMS"
"$py" -B -m unittest discover -s "$u" -v
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
"$py" -B -m s2r_response.drive_score "$tmp/正式"
diff -qr -x '报告.md' "$u/正式" "$tmp/正式"
"$py" -B "$u/check_repeat.py" | cmp - "$u/hold.log"
echo 'MATCH drive'
