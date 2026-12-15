#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
d=unit_tests/task_p30w_s2r_stride/resume
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
if [[ -f "$d/SHA256SUMS" ]]; then sha256sum --quiet -c "$d/SHA256SUMS";fi
case "${1:-verify}" in
    verify)
        "$py" -B -m unittest discover -v -s "$d"
        tmp=$(mktemp -d)
        trap 'rm -r -- "$tmp"' EXIT
        "$py" -Bu -m s2r_stride.resume_run "$tmp/run" "${2:-5}"
        diff -qr -x '报告.md' "$d/正式" "$tmp/run"
        "$py" -Bu -m s2r_stride.resume_check "$tmp/run"
        echo 'MATCH resume';;
    check) "$py" -Bu -m s2r_stride.resume_check "$d/正式";;
    inspect) "$py" -Bu -m s2r_stride.resume_check "$@";;
    isolated) "$py" -Bu -m s2r_stride.resume_isolated;;
    *) exit 2;;
esac
