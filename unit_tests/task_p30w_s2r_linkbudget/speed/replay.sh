#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_linkbudget/speed"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
gpu="$HOME/miniconda3/envs/isaaclab/bin/python"
if [[ -e "$t/SHA256SUMS" ]];then sha256sum --quiet -c "$t/SHA256SUMS";fi
case ${1:-verify} in
 verify)
    "$py" -B -m unittest discover -s "$t" -v
    temp=$(mktemp -d "$t/check.XXXXXX");trap 'rm -rf "$temp"' EXIT
    "$py" -B -m s2r_linkbudget.speed_score "$t/正式" "$temp/fresh"
    diff -qr "$t/正式" "$temp/fresh"
    echo 'MATCH speed';;
 gpu)
    [[ -n ${2:-} && ! -e $2 && ! -L $2 ]] || exit 2
    mkdir "$2"; temp=$(realpath "$2")
    for k in run hold;do
        free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -1)
        (( free>13000 )) || exit 3
        taskset -c 8-11 "$gpu" -Bu -m "s2r_linkbudget.speed_$k" "$temp/$k"
    done
    "$py" -B -m s2r_linkbudget.speed_score "$temp" "$temp/新结果";;
 *) exit 2;;
esac
