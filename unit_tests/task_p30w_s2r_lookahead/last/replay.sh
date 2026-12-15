#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
base="$PWD/unit_tests/task_p30w_s2r_lookahead/last"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
if [ -e "$base/SHA256SUMS" ];then sha256sum --quiet -c "$base/SHA256SUMS";fi
"$py" -B -m unittest discover -s "$base" -v
tmp=$(mktemp -d "$base/run.XXXXXX")
echo "$tmp"
for stage in roll replay cut;do
  "$py" -Bu -m "s2r_lookahead.last_$stage" "$tmp/正式"
done
diff -qr -x '*.md' "$base/正式" "$tmp/正式"
echo "MATCH 6 history runs, 8 pairs, 4 CSV tables and 4 JSON records"
