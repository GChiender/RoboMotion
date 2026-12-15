#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
gpu="$HOME/miniconda3/envs/isaaclab/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_stride"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
mode=${1:-summary}
job(){ "$py" -Bu -m "s2r_stride.$1" "${@:2}"; }
case "$mode" in
    summary) cat "$q/支撑相位.md";;
    scan|list|routes|dispatch|one|patrol|atlas|link|reconcile|review|outage|pending|renew|cycle|drive|chart|periodic) exec bash Tools/p30w_motion/s2r_response/rerun.sh "$@";;
    slip|optics|entry|view|resume) shift;exec bash "$u/$mode/replay.sh" "$@";;
    restore) job recover restore "$o";;
    check|simulate)
        tmp=$(mktemp -d)
        trap 'rm -r -- "$tmp"' EXIT
        src="$q"
        if [[ $mode == simulate ]];then
            n=${2:-8}
            job stride "$tmp/连续" "$n"
            job traction run "$tmp/阻抗" "$n"
            job boundary "$tmp/时序" "$n"
            for d in 连续 阻抗 时序;do diff -qr "$q/$d" "$tmp/$d";done
            src="$tmp"
        fi
        job compare "$src/连续" "$tmp/评分"
        job traction report "$src/阻抗" "$tmp/接触"
        "$gpu" -Bu -m s2r_stride.visual "$src" "$tmp/画面"
        for d in 评分 接触 画面;do diff -qr "$q/$d" "$tmp/$d";done
        echo "MATCH $mode";;
    *) exit 2;;
esac
