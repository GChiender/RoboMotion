#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
gpu="$HOME/miniconda3/envs/isaaclab/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_lighting"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
export MUJOCO_GL=egl
mode=${1:-summary}
job(){ "$py" -Bu -m "s2r_lighting.$1" "${@:2}"; }
case "$mode" in
    summary) cat "$q/双摄光照.md";;
    atlas) job atlas "$o" verify;;
    coverage) "$py" -Bu -m s2r_jointpatrol.coverage "$o";;
    fleet|run|inspect) job agent "$@";;
    queue) shift;job dispatch "$@";;
    settle|real|guard|view|motion|approach) shift;exec bash "$u/$mode/replay.sh" "$@";;
    restore) job recover restore "$o";;
    verify) "$py" -B "$q/verify.py" --local;;
    check|simulate)
        scratch=$(mktemp -d)
        trap 'rm -r -- "$scratch"' EXIT
        input="$q"
        mkdir "$scratch/改线"
        if [[ $mode == simulate ]];then
            for g in 空场 单穿 后向;do job run "$scratch/$g" "${2:-8}";done
            for g in 空场 单穿 后向;do job path "$scratch/改线/$g" "${2:-8}";done
            input=$scratch
        fi
        for prefix in '' '改线/';do
            for group in 空场 单穿 后向;do
                cmp "$input/$prefix$group/回执.json" "$q/$prefix$group/回执.json"
                job rating "$input/$prefix$group" "$scratch/${prefix}核验" "${2:-8}"
            done
        done
        job pairing "$scratch" "$scratch/核验"
        for prefix in '' '改线/';do diff -qr "$q/${prefix}核验" "$scratch/${prefix}核验";done
        echo "MATCH $mode";;
    prior) shift;exec bash Tools/p30w_motion/s2r_scenecam/rerun.sh "$@";;
    *) echo 'summary / atlas / fleet / inspect 原路后向 W101 / run 改线空场 W101 / queue 改线空场/W101 改线后向/W101 / check / simulate / view verify / restore' >&2; exit 2;;
esac
