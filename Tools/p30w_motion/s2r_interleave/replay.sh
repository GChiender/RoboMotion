#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false MUJOCO_GL=egl
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_interleave"
q="$u/main"
o='$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z'
job(){ "$py" -Bu -m "s2r_interleave.$1" "${@:2}"; }
grade(){
  local src=$1 dest=$2
  for hz in 10 15;do
    job grade "$src/实跑$hz" "overlap$hz" "$dest/评估$hz"
    diff -qr "$q/评估$hz" "$dest/评估$hz"
  done
  job queue matrix "$dest/调度"
  job scan "$dest/时序"
  mkdir "$dest/长测"
  job long_check "$dest/长测"
  job congestion "$dest/长测"
  for folder in 时序 调度;do diff -qr "$q/$folder" "$dest/$folder";done
  for f in "$dest/长测"/*;do cmp "$f" "$q/长测/$(basename "$f")";done
  echo 'MATCH 64 physics episodes, 40 queues, 8074 measured decisions'
}
cmd=${1:-summary}
case "$cmd" in
 summary) cat "$q/巡检对照.md";;
 sequence|schedule|dispatch|plan|screen|auto) job queue "$@";;
 prior) shift;exec bash Tools/p30w_motion/s2r_rate/replay.sh "$@";;
 overlap|plane|repeat|switch) shift;exec bash "$u/$cmd/replay.sh" "${@:-verify}";;
 verify) "$py" -B "$q/verify.py";;
 view) job view verify;;
 restore) job recover restore "$o";;
 check) dest=$(mktemp -d);trap 'rm -rf -- "$dest"' EXIT;grade "$q" "$dest";;
 simulate)
    [[ -n ${2:-} && ! -L $2 && ! -e $2 && ${3:-8} =~ ^([1-9]|1[0-6])$ ]] || exit 2
    mkdir -- "$2";dest=$(realpath "$2")
    for hz in 10 15; do bash "$q/run.sh" "overlap$hz" "$dest/实跑$hz" "${3:-8}";done
    grade "$dest" "$dest";;
 long) bash "$q/long.sh" "$2";;
 *) echo 'summary | plan MINUTES [V702] | screen MINUTES | auto NEW_DIR MINUTES | schedule overlap15 | sequence V702=overlap15 | dispatch NEW_DIR V702=overlap10 | verify | check | simulate NEW_DIR | restore | view | overlap | plane | repeat | switch | prior' >&2;exit 2;;
esac
