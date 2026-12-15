#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false MUJOCO_GL=egl
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_rate"
q="$u/main"
o='$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z'
job(){ "$py" -Bu -m "s2r_rate.$1" "${@:2}"; }
grade(){
    local src=$1 dest=$2
    job grade "$src/正式" 30 "$dest/三十"
    job grade "$src/半速" 15 "$dest/十五"
    job grade "$src/代入" v10 "$dest/候选"
    for folder in 三十 十五 候选; do diff -qr "$q/$folder" "$dest/$folder"; done
    job queue matrix "$dest/调度"
    job scan "$dest/时序"
    job bound "$dest/上界"
    for folder in 时序 上界 调度; do diff -qr "$q/$folder" "$dest/$folder"; done
    echo 'MATCH 96 episodes, 33 queues, 279 conditions, 3456 offsets'
}
cmd=${1:-summary}
case "$cmd" in
  summary) cat "$q/巡检对照.md";;
  sequence|schedule|dispatch) job queue "$@";;
  prior) shift;exec bash Tools/p30w_motion/s2r_linkbudget/replay.sh "$@";;
  gpu|spin|ray|load) shift;exec bash "$u/$cmd/replay.sh" "${@:-verify}";;
  verify) "$py" -B "$q/verify.py";;
  view) job view verify;;
  prefix) "$py" -B "$q/prefix_check.py" verify;;
  restore) job recover restore "$o";;
  check) dest=$(mktemp -d);trap 'rm -rf -- "$dest"' EXIT;grade "$q" "$dest";;
  simulate)
    [[ -n ${2:-} && ! -L $2 && ! -e $2 && ${3:-8} =~ ^([1-9]|1[0-6])$ ]] || exit 2
    mkdir -- "$2";dest=$(realpath "$2")
    bash "$q/batch.sh" "$dest/正式" "${3:-8}"
    bash "$q/half.sh" "$dest/半速" "${3:-8}"
    bash "$q/measured.sh" "$dest/代入" "${3:-8}"
    grade "$dest" "$dest";;
  *) echo 'summary | schedule v10 | sequence V702=v10 V720=high V703=v10 | dispatch NEW_DIR V702=v10 | verify | check | simulate NEW_DIR | restore | view | gpu | spin | ray | load | prior' >&2;exit 2;;
esac
