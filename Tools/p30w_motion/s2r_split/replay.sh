#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false MUJOCO_GL=egl
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_split"
q="$u/main"
o='$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z'
job(){ "$py" -Bu -m "s2r_split.$1" "${@:2}"; }
grade(){
  local src=$1 dest=$2
  local rc=0 pid tag
  local -a ids=()
  for tag in point area;do
    job grade "$src/实跑$tag" "$tag" "$dest/评估$tag" &
    ids+=("$!")
  done
  for pid in "${ids[@]}";do wait "$pid" || rc=$?;done
  if ((rc));then return "$rc";fi
  for tag in point area;do
    diff -qr "$q/评估$tag" "$dest/评估$tag"
  done
  job grade "$q/先导" pilot "$dest/先导评估" V724
  job queue matrix "$dest/调度"
  job proof "$q/实测" "$dest/处理"
  job arrival "$dest/处理" "$dest/到达"
  job early "$dest/处理" "$dest/到达" "$dest/先到"
  job cascade_check "$q/延续" "$dest/补测"
  for folder in 处理 调度 先导评估 到达 先到 补测;do diff -qr "$q/$folder" "$dest/$folder";done
  echo 'MATCH 65 physics episodes, 40 queues, paired timing and cascade tests'
}
cmd=${1:-summary}
case "$cmd" in
 summary) cat "$q/巡检对照.md";;
 sequence|schedule|dispatch|plan|screen|auto) job queue "$@";;
 prior) shift;exec bash Tools/p30w_motion/s2r_isolation/replay.sh "$@";;
 link|settle|rear) shift;exec bash "$u/$cmd/replay.sh" "${@:-verify}";;
 verify) "$py" -B "$q/verify.py";;
 view) job view verify;;
 restore) job recover restore "$o";;
 check) dest=$(mktemp -d);trap 'rm -rf -- "$dest"' EXIT;grade "$q" "$dest";;
 simulate)
    [[ -n ${2:-} && ! -L $2 && ! -e $2 && ${3:-8} =~ ^([1-9]|1[0-6])$ ]] || exit 2
    mkdir -- "$2";dest=$(realpath "$2")
    for tag in point area; do bash "$q/run.sh" "$tag" "$dest/实跑$tag" "${3:-8}";done
    grade "$dest" "$dest";;
 clock|cascade)
    [[ ${2:-} = /* && ! -e $2 && ! -L $2 ]] || exit 2
    if [[ "$cmd" == clock ]];then bash "$q/gpu.sh" "$2";else bash "$q/cascade.sh" "$2";fi;;
 *) echo 'summary | plan MINUTES [V702] | screen MINUTES | auto NEW_DIR MINUTES | schedule area | sequence V702=area | dispatch NEW_DIR V702=point | verify | check | simulate NEW_DIR | restore | view | link | settle | rear | clock or cascade NEW_ABS_DIR | prior' >&2;exit 2;;
esac
