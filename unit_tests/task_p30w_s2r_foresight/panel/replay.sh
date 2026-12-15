#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d="$PWD/unit_tests/task_p30w_s2r_foresight/panel"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
export TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING=false
[[ "${1:-verify}" == verify ]] || exit 2
sha256sum --quiet -c "$d/SHA256SUMS"
"$py" -B -m unittest discover -v -s "$d"
work=$(mktemp -d "$d/.verify.XXXXXXXX")
trap 'rm -r -- "$work"' EXIT
"$py" -B -m s2r_foresight.panel_run "$work/正式"
diff -qr -x '报告.md' "$d/正式" "$work/正式"
sha256sum --quiet -c "$d/SHA256SUMS"
echo 'MATCH panel 104 archived jobs and 14 veto scenarios'
