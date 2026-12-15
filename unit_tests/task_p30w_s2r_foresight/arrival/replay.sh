#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
t=unit_tests/task_p30w_s2r_foresight/arrival
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
[[ "${1:-verify}" == verify ]] || exit 2
sha256sum --quiet -c "$t/SHA256SUMS"
"$py" -B -m unittest discover -v -s "$t"
tmp=$(mktemp -d "$t/.replay.XXXXXXXX")
trap 'rm -r -- "$tmp"' EXIT
"$py" -Bu -m s2r_foresight.arrival_run "$tmp"
diff -qr -x '报告.md' "$t/正式" "$tmp"
sha256sum --quiet -c "$t/SHA256SUMS"
echo 'MATCH arrival J504 J506 | 125 geometry fits, 24 station decisions, 2 rejected'
