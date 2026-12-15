#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_reserve/fast"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
gpu="$HOME/miniconda3/envs/isaaclab/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
orig="$t/正式"
case "${1:-check}" in
 check)
   if [[ -f "$t/SHA256SUMS" ]];then sha256sum --quiet -c "$t/SHA256SUMS";fi
   taskset -c 4-7 "$py" -Bu -m s2r_reserve.fast_check "$orig"
   exit 0;;
 gpu|source) ;;
 *) echo 'check | source | gpu' >&2;exit 2;;
esac
tmp=$(mktemp -d "$t/replay.XXXXXXXX")
echo "$tmp"
mkdir "$tmp/优先"
if [[ $1 == gpu ]];then
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  (( free > 13000 )) || { echo "显存不足，暂停复跑" >&2;exit 3; }
  taskset -c 4-7 "$gpu" -Bu -m s2r_reserve.fast_pair "$tmp"
  taskset -c 4-7 "$gpu" -Bu -m s2r_reserve.fast_priority "$tmp/优先"
else
  for prefix in "" "优先/"; do
    for file in 启动.json 逐对.csv;do cp "$orig/$prefix$file" "$tmp/$prefix$file";done
  done
  cp "$orig/优先/版本.json" "$tmp/优先/"
fi
taskset -c 4-7 "$py" -Bu -m s2r_reserve.fast_measure "$tmp" "$tmp"
taskset -c 4-7 "$py" -Bu -m s2r_reserve.fast_measure "$tmp/优先" "$tmp/优先" --priority
taskset -c 4-7 "$py" -Bu -m s2r_reserve.fast_report "$tmp" "$tmp/推理.md"
if [[ $1 == source ]];then
  for file in 推理.md {,优先/}{时序.npz,预算.csv,汇总.json};do cmp "$tmp/$file" "$orig/$file";done
  echo MATCH
fi
