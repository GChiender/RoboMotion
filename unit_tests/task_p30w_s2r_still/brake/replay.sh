#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_still/brake"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
[[ "${1:-verify}" == verify ]] || exit 2
sha256sum --quiet -c "$t/SHA256SUMS"
"$py" -B -m unittest discover -v -s "$t"
tmp=$(mktemp -d "$t/.replay.XXXXXXXX")
trap 'rm -r -- "$tmp"' EXIT
"$py" -Bu -m s2r_still.brake_run "$tmp/branches" repeat
"$py" -Bu -m s2r_still.brake_score "$tmp/branches" "$tmp/run"
diff -qr -x '报告.md' "$t/正式" "$tmp/run"
echo 'MATCH brake 32 prefixes, 396 pilot + 160 formal rows; deduplicated 520 site × arm pairs'
