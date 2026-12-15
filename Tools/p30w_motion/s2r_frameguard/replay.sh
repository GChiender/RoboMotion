#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false MUJOCO_GL=egl
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_frameguard"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
job(){ "$py" -Bu -m "s2r_frameguard.$1" "${@:2}"; }
regrade(){
  job audit "$2" "$1"
  job start_check "$2" "$1"
  job dwell_check "$2" "$1"
  diff -qr "$q/巡检" "$2"
  echo 'MATCH 204'
}
mode=${1:-summary}
case "$mode" in
 summary) cat "$q/画面复核.md";;
 schedule) if [[ $# == 1 || ${2:-} == native ]];then exec bash Tools/p30w_motion/s2r_pairpath/replay.sh schedule native;fi;job dispatch "$@";;
 replay-queue|dispatch) job dispatch "$@";;
 prior) shift;exec bash Tools/p30w_motion/s2r_pairpath/replay.sh "$@";;
 motion|real|pipe) shift;exec bash "$u/$mode/replay.sh" "$@";;
 verify) "$py" -B "$q/verify.py" --local;;
 restore) job recover restore "$o";;
 atlas) job atlas verify;;
 check) dest=$(mktemp -d);trap 'rm -rf -- "$dest"' EXIT;regrade "$q" "$dest/巡检";;
 simulate)
    [[ -n ${2:-} && ! -e $2 && ! -L $2 && ${3:-8} =~ ^([1-9]|1[0-2])$ ]] || exit 2
    mkdir "$2";dest=$(realpath "$2")
    bash "$q/batch.sh" "$dest" "${3:-8}" V{701..732}
    bash "$q/start.sh" "$dest" "${3:-8}"
    bash "$q/dwell.sh" "$dest" "${3:-8}"
    regrade "$dest" "$dest/巡检";;
 *) echo 'summary | schedule [native|clean|front|rear|both] | replay-queue PROFILE V702 V703 | dispatch NEW_DIRECTORY PROFILE V702 | verify | check | atlas | simulate NEW_DIRECTORY | restore | prior | motion | real | pipe' >&2;exit 2;;
esac
