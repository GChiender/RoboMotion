#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false MUJOCO_GL=egl
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_unified"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
job(){ "$py" -Bu -m "s2r_unified.$1" "${@:2}"; }
regrade(){
    job long_check "$1" "$2/巡检"
    job resume_check "$1/恢复" "$2/等帧"
    job bounds "$u" "$2/时钟"
    diff -qr "$q/巡检" "$2/巡检"
    diff -qr "$q/恢复/巡检" "$2/等帧"
    diff -qr "$q/时钟" "$2/时钟"
    echo 'MATCH 512'
}
mode=${1:-summary}
case "$mode" in
 summary) cat "$q/联合复核.md";;
 site|motion-window|window) if [[ "$mode" == motion-window ]];then shift; job lookup motion "$@";else job lookup "$@";fi;;
 schedule|dispatch|replay-queue) job dispatch "$@";;
 prior) shift;exec bash Tools/p30w_motion/s2r_frameguard/replay.sh "$@";;
 motion|real|pipe|periodic) shift;exec bash "$u/$mode/replay.sh" "$@";;
 verify) "$py" -B "$q/verify.py" --local;;
 restore) job recover restore "$o";;
 atlas) job atlas verify;;
 check) dest=$(mktemp -d);trap 'rm -rf -- "$dest"' EXIT; regrade "$q" "$dest";;
 simulate)
    [[ -n ${2:-} && ! -e $2 && ! -L $2 && ${3:-8} =~ ^([1-9]|1[0-8])$ ]] || exit 2
    mkdir "$2";dest=$(realpath "$2")
    bash "$q/batch.sh" "$dest" "${3:-8}"
    bash "$q/extend.sh" "$dest" "${3:-8}"
    bash "$q/resume.sh" "$dest/恢复" "${3:-8}"
    bash "$q/expand.sh" "$dest/恢复" "${3:-8}"
    regrade "$dest" "$dest";;
 *) echo 'summary | schedule [native|clean|pauseC|pauseR] | replay-queue PROFILE V702 V703 | dispatch NEW_FOLDER PROFILE V702 | verify | check | atlas | simulate NEW_FOLDER | restore | prior | motion | real | pipe | periodic' >&2;exit 2;;
esac
