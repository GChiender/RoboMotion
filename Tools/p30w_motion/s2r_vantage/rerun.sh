#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_vantage"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
job(){ "$py" -Bu -m "s2r_vantage.$1" "${@:2}"; }
mode=${1:-check}
case "$mode" in
    list|patrol) exec Tools/p30w_motion/s2r_detour/rerun.sh "$@";;
    routes) cat "$q/核验/路线.csv";;
    site) shift; job replay "$@";;
    contact|timing|vision|view) exec bash "$u/$mode/replay.sh";;
    restore) job archive restore "$o";;
    check|simulate|repeat)
        tmp=$(mktemp -d)
        echo "$tmp"
        root=$q
        case "$mode" in
            simulate)
                root=$tmp
                job study "$root/路线" 18
                for a in shift turn both;do
                    for f in 设计 回执;do cmp "$root/路线/$a/$f.json" "$q/路线/$a/$f.json";done
                done;;
            repeat) job replay batch "$tmp/抽查.json";cmp "$tmp/抽查.json" "$q/抽查.json";echo "MATCH $mode";exit 0;;
        esac
        job audit "$root/路线" "$tmp/核验" 16
        job verdict "$root/路线" "$tmp/核验"
        diff -qr "$tmp/核验" "$q/核验"
        echo "MATCH $mode";;
    *) echo 'rerun.sh list | patrol N411 | routes | site N412 both avoid_later12 | check | simulate | repeat | restore | timing | contact | vision | view' >&2;exit 2;;
esac
