#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_pivot"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
job(){ "$py" -Bu -m "s2r_pivot.$1" "${@:2}"; }
mode=${1:-summary}
case "$mode" in
    summary) cat "$q/转向切换.md";;
    list|routes|dispatch|one|patrol|atlas|link|reconcile) exec bash Tools/p30w_motion/s2r_prefix/rerun.sh "$@";;
    grip|rate|sight|view) shift;exec bash "$u/$mode/replay.sh" "$@";;
    review) shift;job review show "$@";;
    outage)
        tmp=$(mktemp -d)
        trap 'rm -r -- "$tmp"' EXIT
        job outage "$tmp/重连" "${2:-5}"
        diff -qr "$q/重连" "$tmp/重连"
        echo "MATCH outage";;
    restore) job recover "$o";;
    check|simulate)
        tmp=$(mktemp -d)
        trap 'rm -r -- "$tmp"' EXIT
        n=${2:-6}
        src="$q"
        if [[ $mode == simulate ]];then
            src="$tmp"
            job fork "$tmp/替换" "$n"
            job groups "$tmp/替换" "$tmp/分轴" "$n"
            job contact run "$tmp/接触" "$n"
            for d in 替换 分轴 接触;do diff -qr "$q/$d" "$tmp/$d";done
        fi
        job outage "$q/重连" "$n" verify
        job review table "$q/重连" "$tmp/对账"
        diff -qr "$q/对账" "$tmp/对账"
        job compare "$src" "$tmp/评分"
        job contact check "$src/接触" "$tmp/筛查"
        for d in 评分 筛查;do diff -qr "$q/$d" "$tmp/$d";done
        echo "MATCH $mode";;
    *) exit 2;;
esac
