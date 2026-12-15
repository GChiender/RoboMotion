#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d="$PWD/unit_tests/task_p30w_s2r_station/loc"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
export TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING=false
[[ "${1:-verify}" == verify ]] || exit 2
taskset -pc "$("$py" -c 'import os;print(",".join(map(str,sorted(os.sched_getaffinity(0))[:3])))')" "$BASHPID" >/dev/null
sha256sum --quiet -c "$d/SHA256SUMS"
sha256sum --quiet -c "$d/冻结.sha256"
sha256sum --quiet -c "$d/输出.sha256"
"$py" -B -m unittest discover -v -s "$d"
work=$(mktemp -d "$d/.verify.XXXXXXXX")
trap 'rm -r -- "$work"' EXIT
"$py" -B -m s2r_station.loc_fit "$work/开发" dev
"$py" -B -m s2r_station.loc_fit "$work/正式" fixed
"$py" -B -m s2r_station.loc_score "$work"
"$py" -B -m s2r_station.loc_audit "$work"
for g in 开发 正式;do diff -qr -x '报告.md' "$d/$g" "$work/$g";done
sha256sum --quiet -c "$d/SHA256SUMS"
echo 'MATCH loc dev 3 + fixed 24 observations'
