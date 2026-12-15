#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_response"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
job(){ "$py" -Bu -m "s2r_response.$1" "${@:2}"; }
mode=${1:-summary}
case "$mode" in
    summary) cat "$q/执行器响应.md";;
    pending) shift;job pending "$@";;
    scan) shift;job scan "$@";;
    list|routes|dispatch|one|patrol|atlas|link|reconcile|review|outage) exec bash Tools/p30w_motion/s2r_pivot/rerun.sh "$@";;
    cycle|drive|renew|chart) shift;exec bash "$u/$mode/replay.sh" "$@";;
    restore) job recover restore "$o";;
    periodic)
        tmp=$(mktemp -d)
        trap 'rm -r -- "$tmp"' EXIT
        job repeat "$tmp/保持"
        job clocks "$tmp/前缀"
        job echo "$tmp/周期" "${2:-6}"
        job timing "$tmp" "$tmp/复核"
        for d in 保持 前缀 周期 复核;do diff -qr "$q/$d" "$tmp/$d";done
        echo "MATCH periodic";;
    simulate|check)
        tmp=$(mktemp -d)
        trap 'rm -r -- "$tmp"' EXIT
        n=${2:-6}
        src="$q"
        if [[ $mode == simulate ]];then
            src="$tmp"
            job roll run "$tmp/整段" "$n"
            job local "$tmp/短窗" "$n"
            job sensor "$tmp/速度" "$n"
            for d in 整段 短窗 速度;do diff -qr "$q/$d" "$tmp/$d";done
        fi
        job roll check "$src/整段" "$tmp/自由"
        diff -qr "$q/自由" "$tmp/自由"
        job results "$src" "$tmp"
        job timing "$q" "$tmp/复核"
        for d in 局部 读数 复核;do diff -qr "$q/$d" "$tmp/$d";done
        echo "MATCH $mode";;
    *) exit 2;;
esac
