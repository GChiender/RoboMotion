#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
a=unit_tests/task_p30w_s2r_coasting/queue
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
sha256sum --quiet -c "$a/SHA256SUMS"
"$py" -B -m unittest discover -v -s "$a"
case "${1:-verify}" in
  verify) "$py" -B -m s2r_coasting.queue_check verify "${2:-$a/正式}" ;;
  run)
    out="${2:?Please specify a new output directory}"
    mkdir "$out"
    "$py" -B -m s2r_coasting.queue "$out/原始" 6
    "$py" -B -m s2r_coasting.queue_check pack "$out/原始" "$out/正式"
    "$py" -B -m s2r_coasting.queue_check verify "$out/正式"
    cmp "$a/正式/明细.csv" "$out/正式/明细.csv"
    cmp "$a/正式/点检.csv" "$out/正式/点检.csv" ;;
  *) exit 2 ;;
esac
