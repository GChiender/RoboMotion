#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false MUJOCO_GL=egl
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_support"
q="$u/main"
o='$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z'
job(){ "$py" -Bu -m "s2r_support.$1" "${@:2}"; }
replay(){
    local folder="$1"
    job plant fit "$folder/标定" 8
    job compare freeze "$folder"
    job plant transfer "$folder/迁移" 2
    job plant channels "$folder/信号" 8
    job compare check "$folder"
    job phase fit "$folder/相位"
    job phase check "$folder/相位"
    job extension "$folder" 8
    job long "$folder"
    for f in 标定 冻结.json 迁移 信号 对比 相位 前史 整段;do
        diff -qr "$q/$f" "$folder/$f"
    done
    echo 'MATCH 256'
}
mode=${1:-summary}
case "$mode" in
 summary) cat "$q/闭环复核.md";;
 site|sequence|dispatch|schedule) exec bash Tools/p30w_motion/s2r_gapstudy/replay.sh "$@";;
 prior) shift;exec bash Tools/p30w_motion/s2r_gapstudy/replay.sh "$@";;
 contact|short|torque|output) shift;exec bash "$u/$mode/replay.sh" "${@:-verify}";;
 view) job view verify;;
 audit-orders)
    dest=$(mktemp -d);trap 'rm -rf -- "$dest"' EXIT
    job mission matrix "$dest/排单"
    diff -qr "$q/排单" "$dest/排单"
    job ledger verify;;
 patrol)
    [[ -n ${2:-} && ! -e $2 && ! -L $2 && ${3:-8} =~ ^([1-9]|1[0-6])$ ]] || exit 2
    mkdir -- "$2";dest=$(realpath "$2")
    bash "$q/mission.sh" "$dest/巡检" "${3:-8}"
    job mission physics "$dest/巡检" "$dest/复跑"
    diff -qr "$q/复跑" "$dest/复跑";;
 diagnose) "$py" -B "$q/diagnostic.py";;
 verify) "$py" -B "$q/copies.py"; "$py" -B "$q/verify.py";;
 restore) job recover restore "$o";;
 check) dest=$(mktemp -d);trap 'rm -rf -- "$dest"' EXIT;replay "$dest";;
 simulate) [[ -n ${2:-} && ! -e $2 && ! -L $2 ]] || exit 2;mkdir -- "$2";replay "$(realpath "$2")";;
 *) echo 'summary | site V702 | schedule native | sequence V702=pauseC V703=drive | dispatch NEW_DIR V702=drive | simulate NEW_DIR | verify | restore | check | view | patrol NEW_DIR | audit-orders | diagnose | prior | contact | short | torque | output' >&2;exit 2;;
esac
