#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_prefix"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
job(){ "$py" -Bu -m "s2r_prefix.$1" "${@:2}"; }
mode=${1:-summary}
case "$mode" in
    summary) cat "$q/初态对照.md";;
    list|routes|dispatch|one|patrol|atlas|link|reconcile) exec bash Tools/p30w_motion/s2r_lookahead/rerun.sh "$@";;
    past|vision|edge|panel) shift;exec bash "$u/$mode/replay.sh" "$@";;
    restore) job recover "$o";;
    check|simulate)
        tmp=$(mktemp -d)
        trap 'rm -r -- "$tmp"' EXIT
        n=${2:-6}
        src="$q"
        if [[ $mode == simulate ]];then
            src="$tmp"
            job run "$tmp/试验" "$n"
            job refresh "$tmp/刷新" "$tmp/试验" "$n"
            job chain "$tmp" run "$n"
            for d in 试验 刷新 连续;do diff -qr "$q/$d" "$tmp/$d";done
        fi
        job score "$src" "$tmp/复算"
        job chain "$src" score "$tmp/衔接"
        job turns "$src" "$tmp/分解"
        for d in 复算 衔接 分解;do diff -qr "$q/$d" "$tmp/$d";done
        echo "MATCH $mode";;
    *) exit 2;;
esac
