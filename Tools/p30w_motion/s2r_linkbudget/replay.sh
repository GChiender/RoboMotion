#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false MUJOCO_GL=egl
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_linkbudget"
q="$u/main"
o='$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z'
job(){ "$py" -Bu -m "s2r_linkbudget.$1" "${@:2}"; }
grade(){
    local src=$1 dest=$2
    job grade "$src" "$dest/巡检"
    job edge_grade "$src" "$dest/边界"
    job trace "$dest/诊断"
    job bench_clock "$dest/实拍"
    job order matrix "$dest/调度"
    for family in 巡检 边界 诊断 实拍 调度; do
        diff -qr "$q/$family" "$dest/$family"
    done
    echo 'MATCH 66 trials, 30 queues, 10 budgets, 8 camera tests'
}
cmd=${1:-summary}
case "$cmd" in
  summary) cat "$q/巡检复核.md";;
  schedule|sequence|dispatch) job order "$@";;
  prior) shift;exec bash Tools/p30w_motion/s2r_support/replay.sh "$@";;
  site) exec bash Tools/p30w_motion/s2r_support/replay.sh "$@";;
  speed|prefix|source) shift;exec bash "$u/$cmd/replay.sh" "${@:-verify}";;
  verify) "$py" -B "$q/verify.py";;
  view) job view verify;;
  restore) job recover restore "$o";;
  check) dest=$(mktemp -d);trap 'rm -rf -- "$dest"' EXIT;grade "$q" "$dest";;
  simulate)
    [[ -n ${2:-} && ! -L $2 && ! -e $2 && ${3:-8} =~ ^([1-9]|1[0-6])$ ]] || exit 2
    mkdir -- "$2";dest=$(realpath "$2")
    bash "$q/batch.sh" "$dest" "${3:-8}"
    bash "$q/edge.sh" "$dest/整拍" 2 V702 V703
    bash "$q/edge.sh" "$dest/迟到" "${3:-8}"
    grade "$dest" "$dest";;
  *) echo 'summary | schedule native | sequence V702=budget V703=late V704=budget | dispatch NEW_DIR V702=budget | site V702 | verify | check | simulate NEW_DIR | restore | view | speed | prefix | source | prior' >&2;exit 2;;
esac
