#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_sweep"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
job(){ "$py" -Bu -m "s2r_sweep.$1" "${@:2}"; }
mode=${1:-check}
case "$mode" in
    list) cat "$u/atlas/目录.csv";;
    routes) cat "$q/汇总/路线.csv";;
    dispatch) shift; job decision "$@";;
    margins)
        tmp=$(mktemp -d)
        trap 'rm -r -- "$tmp"' EXIT
        "$py" -B "$q/margins.py" "$q" "$tmp"
        cmp "$q/到点复核.csv" "$tmp/到点复核.csv";;
    view) exec bash "$u/view/replay.sh" "$q";;
    atlas|clock|eyes|envelope|seeded) shift; exec bash "$u/$mode/replay.sh" "$@";;
    restore) job recover "$o";;
    check|repeat|simulate)
        tmp=$(mktemp -d)
        trap 'rm -r -- "$tmp"' EXIT
        if [[ "$mode" == repeat ]]; then
            job forced "$tmp/驱动" "${2:-4}"
            diff -qr "$tmp/驱动" "$q/驱动"
        else
            src="$q"
            if [[ "$mode" == simulate ]];then
                src="$tmp"
                job study "$tmp/原带" "${2:-12}" standard
                job study "$tmp/宽带" "${2:-12}" buffer
                cp -r "$q/地图" "$tmp/"
            fi
            job standard "$src/原带" "$tmp/原带核验" "${2:-12}"
            job audit "$src/宽带" "$tmp/宽带核验" buffer "${2:-12}"
            job verdict "$tmp" "$tmp/汇总" "$src"
            for f in 原带核验 宽带核验 汇总; do diff -qr "$tmp/$f" "$q/$f";done
        fi
        echo "MATCH $mode";;
    *) echo "list | routes | dispatch SITE X Y DEG | margins | view | atlas | clock | eyes | envelope | seeded | check | repeat | simulate | restore" >&2;exit 2;;
esac
