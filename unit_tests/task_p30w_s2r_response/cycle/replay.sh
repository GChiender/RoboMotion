#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")/../../.."
[ "${1:-verify}" = verify ] || exit 2
d=unit_tests/task_p30w_s2r_response/cycle
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
sha256sum --quiet -c "$d/SHA256SUMS"
"$py" -B -m unittest discover -s "$d" -v
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
"$py" -Bu -m s2r_response.cycle "$tmp/复算"
"$py" -B -m s2r_response.cycle_report "$tmp/复算"
diff -qr "$d/正式" "$tmp/复算"
echo 'MATCH cycle metrics and report'
