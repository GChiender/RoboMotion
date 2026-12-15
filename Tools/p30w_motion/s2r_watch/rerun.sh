#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_watch"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
job(){ "$py" -Bu -m "s2r_watch.$1" "${@:2}"; }
mode=${1:-check}
case "$mode" in
    site) shift; job replay "$@";;
    list|patrol) exec Tools/p30w_motion/s2r_blind/rerun.sh "$@";;
    routes) cat "$q/路线判定.csv";;
    restore) job archive restore "$o";;
    fit|time) exec bash "$u/$mode/replay.sh";;
    pack) exec bash "$u/pack/replay.sh" check;;
    check|simulate|ordered|repeat)
        tmp=$(mktemp -d)
        echo "$tmp"
        root=$q
        case "$mode" in
            simulate)
                root=$tmp
                for a in control watch; do job missions "$root/$a" 18 "$a"; done
                for a in match deeper;do job phase "$a" "$root/$a" 18;done
                for a in watch control match deeper;do
                    for f in 设计 回执;do cmp "$root/$a/$f.json" "$q/$a/$f.json"; done
                done;;
            repeat) job replay batch "$tmp/抽查.json"; cmp "$tmp/抽查.json" "$q/抽查.json"; echo "MATCH $mode";exit 0;;
            ordered) job repeat "$tmp/时序复跑.json" 19;cmp "$tmp/时序复跑.json" "$q/时序复跑.json";echo "MATCH $mode";exit 0;;
        esac
        job evaluate "$root" "$tmp/核验" 14
        job phase check "$root" 12 "$tmp/对时"
        job verdict "$tmp" "$tmp"
        for name in 核验 对时 调度复核.csv 路线判定.csv;do diff -qr "$tmp/$name" "$q/$name";done
        echo "MATCH $mode";;
    *) echo 'rerun.sh list | patrol N411 | routes | site N411 open [watch|base] | check | simulate | ordered | repeat | restore | fit | time | pack' >&2;exit 2;;
esac
