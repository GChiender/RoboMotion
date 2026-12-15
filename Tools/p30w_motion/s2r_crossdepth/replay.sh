#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false MUJOCO_GL=egl
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_crossdepth"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
job(){ "$py" -Bu -m "s2r_crossdepth.$1" "${@:2}"; }
mode=${1:-summary}
case "$mode" in
 summary) cat "$q/横穿深度.md";;
 replay-queue) shift;job orders "$@";;
 prior) shift;exec bash Tools/p30w_motion/s2r_newaisle/replay.sh "$@";;
 phase|common|twins) shift;exec bash "$u/$mode/replay.sh" "$@";;
 verify) "$py" -B "$q/verify.py" --local;;
 restore) job recover restore "$o";;
 atlas) "$py" -B -c 'from s2r_crossdepth.atlas import HERE,render,require;require(render(HERE)==(HERE/"巡检地图.html").read_text(),"viewer changed");print("MATCH 192")';;
 inspect) job score "${2:-V721}" strict;;
 check)
    work=$(mktemp -d)
    trap 'rm -r -- "$work"' EXIT
    cp --reflink=auto -R "$q/试验" "$work/试验"
    cp -R "$q/日志" "$work/日志"
    cp "$q/新布局.json" "$work/"
    job process "$work" "$work/重评" 6
    job aggregate "$work" "$work/重评"
    diff -qr "$q/巡检" "$work/巡检";;
 simulate)
    [[ -n ${2:-} && ! -e $2 && ! -L $2 ]] || exit 2
    n=${3:-8}
    [[ $n =~ ^([1-9]|1[0-9]|20)$ ]] || exit 2
    mkdir "$2"
    dest=$(realpath "$2")
    cp "$q/新布局.json" "$dest/"
    bash "$q/batch.sh" "$dest" "$n" V721 V{701..720} V{722..732}
    job process "$dest" "$dest/重评" 6
    job aggregate "$dest" "$dest/重评"
    diff -qr "$q/巡检" "$dest/巡检"
    job atlas "$dest";;
 *) echo 'summary | replay-queue V702 V703 | prior | phase | twins | common | inspect V721 | atlas | verify | restore | check | simulate NEW_DIRECTORY' >&2;exit 2;;
esac
