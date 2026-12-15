#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false MUJOCO_GL=egl
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_impulse"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
job(){ "$py" -Bu -m "s2r_impulse.$1" "${@:2}"; }
mode=${1:-summary}
case "$mode" in
 summary) cat "$q/驱动分离.md";;
 dispatch|replay-queue) shift;job agent "$mode" "$@";;
 prior) shift;exec bash Tools/p30w_motion/s2r_driveclock/replay.sh "$@";;
 echo|hold|sight|lens) shift;exec bash "$u/$mode/replay.sh" "$@";;
 atlas) job atlas "$o";;
 edges) job edge_check;;
 verify) "$py" -B "$q/verify.py" --local;;
 restore) job recover restore "$o";;
 simulate|check)
    n=${2:-4}
    [[ $n =~ ^[1-8]$ ]] || exit 2
    work=$(mktemp -d)
    trap 'rm -r -- "$work"' EXIT
    if [[ $mode == simulate ]]; then
        job grid "$work/标定" "$n"
        job isolate "$work/标定" "$work/分离" "$n"
        job tracks "$work/标定" "$work/整段" "$n"
        job join "$work" "$u/echo/正式" "$work/对照"
        for sub in 标定 分离 整段 对照;do diff -qr "$q/$sub" "$work/$sub";done
        echo "MATCH 20 settings, 6363 events, 36 trajectories and matched frames"
    else
        job patrol "$q/试验" "$work/巡检" "$n"
        diff -qr "$q/巡检" "$work/巡检"
    fi;;
 patrol)
    [[ -n ${2:-} && ! -e $2 && ! -L $2 ]] || exit 2
    bash Tools/p30w_motion/s2r_impulse/group.sh "$(realpath -m "$2")" "${3:-8}" K{601..632};;
 *) echo 'summary | dispatch K603 K615 | replay-queue K610 K603 | atlas | edges | prior | echo | hold | sight | lens | verify | restore | simulate | check | patrol /new/path' >&2;exit 2;;
esac
