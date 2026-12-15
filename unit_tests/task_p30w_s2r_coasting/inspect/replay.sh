#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
a=unit_tests/task_p30w_s2r_coasting/inspect
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
sha256sum --quiet -c "$a/SHA256SUMS"
"$py" -B -m unittest discover -v -s "$a"
"$py" -B -m unittest discover -v -s unit_tests/task_p30w_s2r_coast/view
tmp="$(mktemp -d "$PWD/$a/.repeat.XXXXXXXX")"
printf '独立复算目录 %s\n' "$tmp"
"$py" -B -m s2r_coasting.inspect_stop "$tmp/正式"
diff -qr "$a/正式" "$tmp/正式"
echo "原始证据摘要、时标、四表与复盘逐字节一致"
