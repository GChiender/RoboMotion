#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
d="$PWD/unit_tests/task_p30w_s2r_passage/aim"
src="$d/正式"
sha256sum --quiet -c "$d/SHA256SUMS"
"$py" -B -m unittest discover -v -s "$d"
tmp=$(mktemp -d)
echo "$tmp"
job(){ "$py" -Bu -m "s2r_passage.aim_$1" "${@:2}"; }
case "${1:-check}" in
  simulate)
    root="$tmp"
    for phase in dev test;do
      job run "$root" "$phase"
      job check "$root" "$phase" "$tmp"
      for kind in inputs outputs;do cmp "$root/$phase-$kind.json" "$src/$phase-$kind.json";done
    done
    job extend launch "$root"
    for item in 设计 回执;do cmp "$root/延长/$item.json" "$src/延长/$item.json";done;;
  check)
    root="$src"
    for phase in dev test;do job check "$root" "$phase" "$tmp";done;;
  *) exit 2;;
esac
job extend review "$root" "$tmp"
job metrics "$root" "$tmp"
job summary "$root" "$tmp"
cmp "$tmp/选择.json" "$src/选择.json"
for path in "$src"/*.csv;do cmp "$tmp/${path##*/}" "$path";done
echo 'MATCH aim'
