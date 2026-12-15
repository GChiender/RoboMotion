#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
base="$PWD/unit_tests/task_p30w_s2r_sweep/clock"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
if [ -e "$base/SHA256SUMS" ];then sha256sum --quiet -c "$base/SHA256SUMS";fi
"$py" -B -m unittest discover -s "$base" -v
tmp=$(mktemp -d "$base/run.XXXXXX")
echo "$tmp"
"$py" -Bu -m s2r_sweep.clock_review "$tmp/正式"
"$py" -Bu -m s2r_sweep.clock_evidence "$tmp/正式"
diff -qr -x '*.md' "$base/正式" "$tmp/正式"
echo "MATCH SR9, 24 rollouts, 16 MIT edges, 2928 clock sensitivity rows"
