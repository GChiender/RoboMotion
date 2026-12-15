#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_impact/stream"
source_dir="$t/正式"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
gpu="$HOME/miniconda3/envs/isaaclab/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
if test -f "$t/SHA256SUMS"; then sha256sum --quiet -c "$t/SHA256SUMS";fi
tmp=$(mktemp -d "$t/replay.XXXXXXXX")
echo "$tmp"
mode=${1:-check}
case "$mode" in
  check) ;;
  gpu)
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    (( free>13000 )) || { echo '空闲显存不足';exit 3; }
    taskset -c 4-7 "$gpu" -Bu -m s2r_impact.stream_gpu "$tmp"
    taskset -c 4-7 "$gpu" -Bu -m s2r_impact.stream_pilot "$tmp"
    taskset -c 4-7 "$gpu" -Bu -m s2r_impact.stream_bounded "$tmp"
    source_dir="$tmp";;
  *) echo 'check | gpu'; exit 2;;
esac
taskset -c 4-7 "$py" -Bu -m s2r_impact.stream_audit "$source_dir" "$tmp"
taskset -c 4-7 "$py" -Bu -m s2r_impact.stream_report "$tmp" "$source_dir"
if [[ "$mode" == check ]];then
 for file in "$tmp"/*;do cmp "$file" "$source_dir/$(basename "$file")";done
 echo MATCH
fi
