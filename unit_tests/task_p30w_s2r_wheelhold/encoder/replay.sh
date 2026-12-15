#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
q="$PWD/unit_tests/task_p30w_s2r_wheelhold/encoder"
p="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
[[ ${1:-verify} == verify ]] || exit 2
sha256sum --quiet -c "$q/SHA256SUMS"
"$p" -B -m unittest discover -v -s "$q"
tmp=$(mktemp -d "$q/.replay.XXXXXXXX")
trap 'rm -r -- "$tmp"' EXIT
"$p" -Bu -m s2r_wheelhold.encoder "$tmp"
diff -qr -x '报告.md' "$q/正式" "$tmp"
sha256sum --quiet -c "$q/SHA256SUMS"
echo 'MATCH encoder C x 4 + D12, 130960 physics steps, 14721 overlapping comparisons'
