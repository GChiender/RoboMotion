#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
gpu="$HOME/miniconda3/envs/isaaclab/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_still"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
export MUJOCO_GL=egl
mode=${1:-summary}
job(){ "$py" -Bu -m "s2r_still.$1" "${@:2}"; }
case "$mode" in
    summary) cat "$q/驻停复核.md";;
    prior) shift;exec bash Tools/p30w_motion/s2r_lighting/rerun.sh "$@";;
    coverage) "$py" -Bu -m s2r_jointpatrol.coverage "$o";;
    fleet|run|inspect) job agent "$@";;
    queue) shift;job dispatch "$@";;
    pose|brake|real) shift;exec bash "$u/$mode/replay.sh" "$@";;
    restore) job recover restore "$o";;
    unified) job unified 空场 "${2:-8}";job unified 单穿 "${2:-8}";;
    verify) "$py" -B "$q/verify.py" --local;;
    check|simulate)
        work=$(mktemp -d)
        trap 'rm -r -- "$work"' EXIT
        src="$q/姿态"
        if [[ $mode == simulate ]];then
            for g in 空场 单穿 后向;do
                rule=pose
                if [[ $g == 后向 ]];then rule=combined;fi
                job experiment "$work/$g" "${2:-8}" "$rule"
                cmp "$work/$g/回执.json" "$src/$g/回执.json"
            done
            src="$work"
        fi
        for g in 空场 单穿 后向;do job rating "$src/$g" "$work/核验" "${2:-8}";done
        job compare "$src" "$work/核验"
        diff -qr "$work/核验" "$q/姿态/核验"
        echo "MATCH $mode";;
    *) echo 'summary / fleet / inspect 驻停单穿 W105 / run 驻停后向 W106 / queue 驻停单穿/W105 驻停后向/W106 / check / simulate / restore' >&2; exit 2;;
esac
