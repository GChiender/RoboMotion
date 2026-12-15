#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_linkbudget/prefix"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING=false
build(){
    "$py" -Bu -m s2r_linkbudget.prefix_run fit "$1"
    "$py" -Bu -m s2r_linkbudget.prefix_run verify "$1"
    "$py" -Bu -m s2r_linkbudget.prefix_margin "$1"
    cp --no-clobber "$t/正式/报告.md" "$1/报告.md"
}
case ${1:-verify} in
  verify)
    if [[ -f "$t/SHA256SUMS" ]];then sha256sum --quiet -c "$t/SHA256SUMS";fi
    "$py" -B -m unittest discover -v -s "$t"
    tmp=$(mktemp -d);trap 'rm -rf -- "$tmp"' EXIT
    build "$tmp/out"
    diff -qr "$tmp/out" "$t/正式"
    echo 'MATCH prefix';;
  run) [[ -n ${2:-} && ! -e "$2" && ! -L "$2" ]] || exit 2;build "$2";;
  *) exit 2;;
esac
