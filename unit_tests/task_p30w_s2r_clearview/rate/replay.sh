#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_clearview/rate"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
case "${1:-verify}" in
    verify)
        sha256sum --quiet -c "$t/SHA256SUMS"
        "$py" -B -m unittest discover -v -s "$t"
        tmp=$(mktemp -d)
        trap 'rm -r -- "$tmp"' EXIT
        "$py" -Bu -m s2r_clearview.rate_run "$tmp/run" "${2:-4}"
        "$py" -Bu -m s2r_clearview.rate_proxy "$tmp/run"
        diff -qr -x '报告.md' "$t/正式" "$tmp/run"
        echo MATCH rate;;
    *) exit 2;;
esac
