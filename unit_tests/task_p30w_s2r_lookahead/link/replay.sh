#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
a=unit_tests/task_p30w_s2r_lookahead/link
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
sha256sum --quiet -c "$a/SHA256SUMS"
case "${1:-verify}" in
  verify)
    "$py" -B -m unittest discover -v -s "$a"
    "$py" -B -m s2r_lookahead.link_check verify "${2:-$a/正式}" ;;
  show) "$py" -B -m s2r_lookahead.link_read "$a/正式" "$2" "$3" ;;
  run)
    out="${2:?Please specify a new output directory}"
    mkdir "$out"
    "$py" -B -m s2r_lookahead.link "$out/原始" 5
    "$py" -B -m s2r_lookahead.link_check pack "$out/原始" "$out/正式"
    "$py" -B -m s2r_lookahead.link_check score "$out/正式"
    "$py" -B -m s2r_lookahead.link_check verify "$out/正式"
    cmp "$a/原始/回执.json" "$out/原始/回执.json"
    for f in 明细.csv 失联.csv 点检.csv 汇总.json 复盘.md;do cmp "$a/正式/$f" "$out/正式/$f";done ;;
  *) exit 2 ;;
esac
