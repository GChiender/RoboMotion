#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_detour"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
job(){ "$py" -Bu -m "s2r_detour.$1" "${@:2}"; }
mode=${1:-check}
case "$mode" in
    site) shift; job replay "$@";;
    list|patrol) exec Tools/p30w_motion/s2r_watch/rerun.sh "$@";;
    routes) cat "$q/核验/路线.csv";;
    restore) job archive restore "$o";;
    drive|lead|view) exec bash "$u/$mode/replay.sh";;
    kit) exec bash "$u/kit/replay.sh" check;;
    check|simulate|repeat)
        tmp=$(mktemp -d)
        echo "$tmp"
        root=$q
        case "$mode" in
            simulate)
                root=$tmp
                job corrected "$root/复验" 16
                for f in 设计 回执;do cmp "$root/复验/$f.json" "$q/复验/$f.json";done;;
            repeat) job replay batch "$tmp/抽查.json";cmp "$tmp/抽查.json" "$q/抽查.json";echo "MATCH $mode";exit 0;;
        esac
        job score "$root/复验" "$tmp/核验" 12
        job compare "$root/复验" "$tmp/核验" "$tmp/核验" "$q/巡检"
        job coverage "$tmp/全图" 10
        for name in 核验 全图;do diff -qr "$tmp/$name" "$q/$name";done
        echo "MATCH $mode";;
    *) echo 'rerun.sh list | patrol N411 | routes | site N412 avoid later12 | check | simulate | repeat | restore | drive | lead | kit | view' >&2;exit 2;;
esac
