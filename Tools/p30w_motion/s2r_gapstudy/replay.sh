#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false MUJOCO_GL=egl
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_gapstudy"
q="$u/main"
o='$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z'
job(){ "$py" -Bu -m "s2r_gapstudy.$1" "${@:2}"; }
regrade(){
    job score "$1" "$2/核验"
    diff -qr "$q/核验" "$2/核验"
    job worlds "$2/建模"
    diff -qr "$q/建模" "$2/建模"
    job review build "$1" "$2/调度"
    diff -qr "$q/调度" "$2/调度"
    echo 'MATCH 128'
}
mode=${1:-summary}
case "$mode" in
 summary) cat "$q/项目复核.md";;
 site|sequence|dispatch) job dispatch "$@";;
 schedule)
    case ${2:-native} in
     native|pauseC) exec bash Tools/p30w_motion/s2r_unified/replay.sh schedule "${2:-native}";;
     *) job review "${@:2}";;
    esac;;
 prior) shift;exec bash Tools/p30w_motion/s2r_unified/replay.sh "$@";;
 motion|real|isolate|clock) shift;exec bash "$u/$mode/replay.sh" "$@";;
 atlas) job atlas verify;;
 verify) "$py" -B "$q/verify.py" --full;;
 restore) job recover restore "$o";;
 check) dest=$(mktemp -d);trap 'rm -rf -- "$dest"' EXIT;regrade "$q" "$dest";;
 simulate)
    [[ -n ${2:-} && ! -e $2 && ! -L $2 && ${3:-8} =~ ^([1-9]|1[0-6])$ ]] || exit 2
    mkdir -- "$2";dest=$(realpath "$2")
    bash "$q/batch.sh" "$dest" "${3:-8}"
    bash "$q/drive.sh" "$dest/前进" "${3:-8}"
    regrade "$dest" "$dest";;
 *) echo 'summary | site V702 | schedule native | sequence V702=pauseC V703=drive | dispatch NEW_DIR V702=drive | simulate NEW_DIR | verify | restore | check | atlas | prior | motion | real | isolate | clock' >&2;exit 2;;
esac
