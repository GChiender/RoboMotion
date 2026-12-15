#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
a=unit_tests/task_p30w_s2r_lookahead/reconcile
src=unit_tests/task_p30w_s2r_lookahead/link/正式
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
sha256sum --quiet -c "$a/SHA256SUMS"
case "${1:-verify}" in
  verify)
    "$py" -B -m unittest discover -v -s "$a"
    "$py" -B -m s2r_lookahead.link_reconcile verify "${2:-$a/正式}" "${3:-$src}" ;;
  show) "$py" -B -m s2r_lookahead.link_reconcile show "$src" "$2" "$3" ;;
  run)
    out="${2:?Please specify a new output directory}"
    "$py" -B -m s2r_lookahead.link_reconcile run "$src" "$out"
    "$py" -B -m s2r_lookahead.link_reconcile verify "$out" "$src"
    diff -qr "$a/正式" "$out" ;;
  *) exit 2 ;;
esac
