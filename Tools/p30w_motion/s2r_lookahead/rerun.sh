#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_lookahead"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
job(){ "$py" -Bu -m "s2r_lookahead.$1" "${@:2}"; }
mode=${1:-routes}
prior=Tools/p30w_motion/s2r_coasting/rerun.sh
case "$mode" in
    list|atlas) exec bash "$prior" "$@";;
    routes) cat "$q/汇总/调度.csv";;
    dispatch|one|patrol) shift;job decision "$mode" "$@";;
    phase|last|optic|window|link|reconcile) shift;exec bash "$u/$mode/replay.sh" "$@";;
    restore) job recover "$o";;
    check|simulate)
        tmp=$(mktemp -d)
        trap 'rm -r -- "$tmp"' EXIT
        n=${2:-8}
        src="$q"
        if [[ $mode == simulate ]];then
            src="$tmp"
            job study "$tmp/前停" "$n" known
            job split "$tmp/分段" "$n"
            job clocks "$tmp/异时" "$n"
        fi
        job grade "$src/前停" "$tmp/前停核验" wait "$n"
        job grade "$src/分段" "$tmp/分段核验" split "$n"
        job stream "$src/异时" "$tmp/异时核验" "$n"
        job results "$tmp" "$tmp/汇总" "$src"
        for d in 前停核验 分段核验 异时核验 汇总;do diff -qr "$q/$d" "$tmp/$d";done
        echo "MATCH $mode";;
    *) exit 2;;
esac
