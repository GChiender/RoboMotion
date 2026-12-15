#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_blind"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
job(){ "$py" -Bu -m "s2r_blind.$1" "${@:2}"; }
mode=${1:-check}
case "$mode" in
    site) [[ $# == 5 ]] || exit 2; job replay "${@:2}";exit 0;;
    list|patrol) exec Tools/p30w_motion/s2r_impact/rerun.sh "$@";;
    restore) job archive restore "$o";exit 0;;
    cold) exec bash "$u/cold/replay.sh" check;;
    rear|clock) exec bash "$u/$mode/replay.sh";;
    check|simulate|images|repeat) ;;
    *) echo 'rerun.sh site entry N415 early lookout | list | patrol N415 | check | simulate | repeat | restore | cold | rear | clock | images' >&2;exit 2;;
esac
tmp=$(mktemp -d)
echo "$tmp"
root="$q"
case "$mode" in
    images) job transfer "$tmp/实录";diff -qr "$tmp/实录" "$q/实录";;
    repeat) job replay batch "$tmp/抽查.json";cmp "$tmp/抽查.json" "$q/抽查.json";;
    check|simulate)
        if [[ "$mode" == simulate ]];then
            root="$tmp"
            job runs "$root/巡检" 18
            job extension "$root" 18
            for g in 巡检 候位 新时刻; do
                for n in 设计 回执;do cmp "$root/$g/$n.json" "$q/$g/$n.json";done
            done
        fi
        job compare "$root" "$tmp/核验" 12
        diff -qr "$tmp/核验" "$q/核验"
        job reviews "$root" "$tmp/停等.csv"
        cmp "$tmp/停等.csv" "$q/复核.csv";;
esac
echo "MATCH $mode"
