#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_sentinel"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
job(){ "$py" -Bu -m "s2r_sentinel.$1" "${@:2}"; }
mode=${1:-check}
case "$mode" in
    list) exec Tools/p30w_motion/s2r_detour/rerun.sh "$@";;
    sweep|unsweep)
        tmp=$(mktemp -d)
        echo "$tmp"
        if [[ $mode == sweep ]];then
            job breadth "$tmp/整批" 18
            job casebook check "$tmp/整批"
            job ledger "$tmp/整批" "$tmp/全类核验"
            job casebook compare "$tmp"
            cmp "$q/全类核验/汇总.json" "$tmp/全类核验/汇总.json"
            echo 'MATCH sweep'
        else
            job casebook recover "$tmp/回读"
            diff -qr "$q/整批" "$tmp/回读/整批"
            diff -qr "$q/全类核验" "$tmp/回读/全类核验"
            echo 'MATCH unsweep'
        fi;;
    routes) cat "$q/核验/路线.csv";;
    site) shift; job replay "$@";;
    phase|camera|sight) exec bash "$u/$mode/replay.sh";;
    restore) job archive restore "$o";;
    check|simulate|repeat)
        tmp=$(mktemp -d)
        echo "$tmp"
        root=$q
        case "$mode" in
            simulate)
                root=$tmp
                job study "$root/巡检" 18
                for f in 设计 回执;do cmp "$root/巡检/$f.json" "$q/巡检/$f.json";done;;
            repeat) job replay batch "$tmp/抽查.json";cmp "$tmp/抽查.json" "$q/抽查.json";echo "MATCH $mode";exit 0;;
        esac
        job audit "$root/巡检" "$tmp/核验" 16
        job verdict "$root/巡检" "$tmp/核验"
        diff -qr "$tmp/核验" "$q/核验"
        echo "MATCH $mode";;
    dispatch) shift; job admission "$@";;
    *) echo 'rerun.sh list | routes | sweep | unsweep | dispatch N411 wide offline-ok | site N411 avoid_minusW1500 | check | simulate | repeat | restore | phase | camera | sight' >&2;exit 2;;
esac
