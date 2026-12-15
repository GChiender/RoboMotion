#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
t=$PWD/unit_tests/task_p30w_s2r_wheelhold/witness
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
[[ "${1:-verify}" == verify || "$1" == audit ]] || exit 2
sha256sum --quiet -c "$t/SHA256SUMS"
"$py" -B -m unittest discover -v -s "$t"
tmp=$(mktemp -d "$t/.check.XXXXXXXX")
trap 'rm -r -- "$tmp"' EXIT
base=$t/物理
if [[ "${1:-verify}" == verify ]];then
  base=$tmp/raw
  bash "$t/batch.sh" "$base"
fi
"$py" -Bu -m s2r_wheelhold.witness_audit "$base" "$tmp/output"
diff -qr -x 报告.md "$t/正式" "$tmp/output"
sha256sum --quiet -c "$t/SHA256SUMS"
echo "MATCH witness 32 legacy / 4 pairs / 96 crossings / 8 physical"
