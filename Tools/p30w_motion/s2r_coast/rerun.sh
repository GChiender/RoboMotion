#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_coast"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
job(){ "$py" -Bu -m "s2r_coast.$1" "${@:2}"; }
mode=${1:-check}
case "$mode" in
    list) cat "$q/地图/目录.csv";;
    routes) cat "$q/汇总/调度.csv";;
    patrol) shift; job patrol "$@";;
    one) shift; job single "$@";;
    fleet|atlas) shift; exec bash "$u/$mode/replay.sh" "$@";;
    dispatch) shift; job decision "$@";;
    view) exec bash "$u/view/replay.sh" "$q";;
    load|lead|fresh) shift; exec bash "$u/$mode/replay.sh" "$@";;
    restore) job recover "$o";;
    check|simulate)
        job provenance
        tmp=$(mktemp -d)
        trap 'rm -r -- "$tmp"' EXIT
        n=${2:-8}
        mkdir "$tmp"/{核验,早核,新图,提前,回放}
        job proof "$tmp/筛查" "$n"
        src="$q"
        if [[ "$mode" == simulate ]];then
            src="$tmp"
            for kind in standard buffer;do job study "$tmp/回放/$kind" "$kind" "$n";done
            for kind in straight pulse;do job novel "$tmp/新图/$kind" "$kind" "$n";done
            for kind in standard buffer new;do job anticipate "$tmp/提前/$kind" "$kind" "$n";done
        fi
        for kind in standard buffer;do job audit "$src/回放/$kind" "$tmp/核验/$kind" "$n";done
        for kind in straight pulse;do job audit "$src/新图/$kind" "$tmp/核验/$kind" "$n";done
        for kind in standard buffer new;do job early_check "$src/提前/$kind" "$tmp/早核/$kind" "$n";done
        job audit pairs "$src" "$tmp/核验" "$tmp/逐拍" "$n"
        job early_check pairs "$src" "$tmp/早核" "$tmp/核验" "$tmp/预测" "$n"
        job verdict "$src" "$tmp" "$tmp/汇总"
        job windows "$src" "$tmp/汇总"
        for f in 筛查 核验 早核 逐拍 预测 汇总; do diff -qr "$tmp/$f" "$q/$f";done
        echo "MATCH $mode";;
    *) echo "patrol SITE [nominal|link] | one SITE [straight|pulse|predict] [case] | fleet | atlas | list | routes | dispatch SITE X Y DEG | view | load | lead | fresh | check | simulate | restore" >&2;exit 2;;
esac
