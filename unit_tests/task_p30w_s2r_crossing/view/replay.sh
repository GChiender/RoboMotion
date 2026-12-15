#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
[[ "${1:-verify}" == verify ]] || exit 2
d=unit_tests/task_p30w_s2r_crossing/view
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
sha256sum --quiet -c "$d/SHA256SUMS"
"$py" -B -m unittest discover -v -s "$d"
scratch=$(mktemp -d)
trap 'rm -r -- "$scratch"' EXIT
"$py" -B -m s2r_crossing.view "$d/../main/三维" "$scratch/view.html"
cmp "$scratch/view.html" "$d/正式/巡检预警.html"
node "$d/check.cjs" "$d/正式/巡检预警.html"
echo 'MATCH view'
