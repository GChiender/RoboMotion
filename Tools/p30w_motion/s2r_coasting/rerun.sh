#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_coasting"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
job(){ "$py" -Bu -m "s2r_coasting.$1" "${@:2}"; }
mode=${1:-check}
case "$mode" in
 list) cat "$q/地图/目录.csv";;
 routes) cat "$q/汇总/调度.csv";;
 patrol) shift; job patrol "$@";;
 atlas) t=$(mktemp -d); trap 'rm -r -- "$t"' EXIT; job atlas "$t/巡检布局.html"; cmp "$t/巡检布局.html" "$q/巡检布局.html"; echo "$q/巡检布局.html";;
 dispatch|one) shift; job decision "$mode" "$@";;
 view) exec bash "$u/view/replay.sh" "$q";;
 brake|inspect|vision|change|clock|queue) shift; exec bash "$u/$mode/replay.sh" "$@";;
 restore) job recover "$o";;
 check|simulate)
    tmp=$(mktemp -d)
    trap 'rm -r -- "$tmp"' EXIT
    n=${2:-8}
    job world "$tmp/地图"
    diff -qr "$q/地图" "$tmp/地图"
    ref="$q"
    if [[ $mode == simulate ]];then
        ref="$tmp"
        job trial "$tmp/开发" dev "$n"
        job batch "$tmp/切换" dev "$n"
        job trial "$tmp/减速回归" test "$n"
        job batch "$tmp/切换回归" test "$n"
        job held "$tmp/留图" "$n"
    fi
    audit(){
        job check "$ref/$1" "$tmp/$2" "$n" "$3" "$4"
        diff -qr "$q/$2" "$tmp/$2"
        echo "MATCH $2"
    }
    audit 开发 减速核验 dev taper
    audit 切换 切换核验 dev blend
    audit 减速回归 减速复核 test taper
    audit 切换回归 切换复核 test blend
    job offline "$ref/留图" "$tmp/留图核验" "$n"
    diff -qr "$q/留图核验" "$tmp/留图核验"
    job report "$tmp" "$tmp/汇总"
    diff -qr "$q/汇总" "$tmp/汇总"
    echo "MATCH $mode";;
 *) exit 2;;
esac
