#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false MUJOCO_GL=egl
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_isolation"
q="$u/main"
o='$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z'
job(){ "$py" -Bu -m "s2r_isolation.$1" "${@:2}"; }
grade(){
  local src=$1 dest=$2
  for tag in history isolated;do
    job grade "$src/实跑$tag" "$tag" "$dest/评估$tag"
    diff -qr "$q/评估$tag" "$dest/评估$tag"
  done
  job queue matrix "$dest/调度"
  job trace "$q/实测" "$dest/处理"
  job reserve_check "$q/避让复测" "$dest/争用"
  job state_run "$dest/起点"
  for folder in 处理 调度 起点 争用;do diff -qr "$q/$folder" "$dest/$folder";done
  echo 'MATCH 64 physics episodes, 40 queues, two full clocks, 104 turn replays'
}
cmd=${1:-summary}
case "$cmd" in
 summary) cat "$q/巡检对照.md";;
 sequence|schedule|dispatch|plan|screen|auto) job queue "$@";;
 prior) shift;exec bash Tools/p30w_motion/s2r_interleave/replay.sh "$@";;
 coast|brake|tiles) shift;exec bash "$u/$cmd/replay.sh" "${@:-verify}";;
 verify) "$py" -B "$q/verify.py";;
 view) job view verify;;
 restore) job recover restore "$o";;
 check) dest=$(mktemp -d);trap 'rm -rf -- "$dest"' EXIT;grade "$q" "$dest";;
 simulate)
    [[ -n ${2:-} && ! -L $2 && ! -e $2 && ${3:-8} =~ ^([1-9]|1[0-6])$ ]] || exit 2
    mkdir -- "$2";dest=$(realpath "$2")
    for tag in history isolated; do bash "$q/run.sh" "$tag" "$dest/实跑$tag" "${3:-8}";done
    grade "$dest" "$dest";;
 clock)
    [[ ${2:-} = /* && ! -e $2 && ! -L $2 ]] || exit 2
    bash "$q/gpu.sh" "$2" & pid=$!
    while kill -0 "$pid" 2>/dev/null; do
      if [[ -s "$2/实验8.csv" ]] && [[ $(wc -l < "$2/实验8.csv") -eq 393 ]];then job score "$2";break;fi
      sleep 2
    done
    wait "$pid"
    job trace "$2" "$2/处理";;
 *) echo 'summary | plan MINUTES [V702] | screen MINUTES | auto NEW_DIR MINUTES | schedule isolated | sequence V702=isolated | dispatch NEW_DIR V702=history | verify | check | simulate NEW_DIR | restore | view | coast | brake | tiles | clock NEW_ABS_DIR | prior' >&2;exit 2;;
esac
