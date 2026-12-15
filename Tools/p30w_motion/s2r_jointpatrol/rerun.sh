#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
gpu="$HOME/miniconda3/envs/isaaclab/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_jointpatrol"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
export MUJOCO_GL=egl
mode=${1:-summary}
job(){ "$py" -Bu -m "s2r_jointpatrol.$1" "${@:2}"; }
case "$mode" in
    summary) cat "$q/联合巡检.md";;
    coverage) job coverage "$o";;
    fleet|run|inspect) job agent "$@";;
    turn|optic|arrival|terminal|frames|view) shift;exec bash "$u/$mode/replay.sh" "$@";;
    restore) job recover restore "$o";;
    verify) "$py" -B "$q/verify.py" --local;;
    check|simulate)
        scratch=$(mktemp -d)
        trap 'rm -r -- "$scratch"' EXIT
        input="$q"
        if [[ $mode == simulate ]];then
            for g in 原控 纠偏 联合;do job experiment "$scratch/$g" "${2:-8}";done
            for g in 微调 转向;do job develop "$scratch/$g" "${2:-8}";done
            for g in 面板 新图 旧图;do job final "$scratch/$g" "${2:-8}";done
            input=$scratch
        fi
        for group in 新图 联合 原控 纠偏 微调 转向 旧图 面板;do
            cmp "$input/$group/回执.json" "$q/$group/回执.json"
            job audit "$input/$group" "$scratch/核验" "${2:-8}"
        done
        job comparison "$input" "$scratch/核验"
        diff -qr "$q/核验" "$scratch/核验"
        echo "MATCH $mode";;
    prior) shift; exec bash Tools/p30w_motion/s2r_earlystop/rerun.sh "$@";;
    *) echo 'summary / fleet / inspect 新图 W107 / run 新图 W107 guard_once_late_forecast / check / simulate / view verify / restore' >&2; exit 2;;
esac
