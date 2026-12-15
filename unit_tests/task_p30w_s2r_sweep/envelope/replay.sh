#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
a=unit_tests/task_p30w_s2r_sweep/envelope
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
sha256sum --quiet -c "$a/SHA256SUMS"
"$py" -B -m unittest discover -v -s "$a"
"$py" -B -m unittest discover -v -s unit_tests/task_p30w_s2r_passage/main
tmp="$(mktemp -d "$PWD/$a/.repeat.XXXXXXXX")"
printf '复算目录 %s\n' "$tmp"
"$py" -B -m s2r_sweep.envelope_audit "$tmp"
for f in report.json avoid_clear.csv direct_clear.csv planar.csv; do cmp "$a/正式/$f" "$tmp/$f"; done
echo "四表逐字节一致"
