#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_continuum"
q="$u/main"
o='$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z'
job(){ "$py" -Bu -m "s2r_continuum.$1" "${@:2}"; }
cmd=${1:-summary}
case "$cmd" in
 clock|long-clock)
    [[ ${2:-} = /* && ! -e $2 && ! -L $2 ]] || exit 2
    if [[ $cmd == clock ]];then exec bash "$q/gpu.sh" "$2";else exec bash "$q/long.sh" "$2";fi;;
 prior) shift;exec bash Tools/p30w_motion/s2r_headstart/replay.sh "$@";;
 brake|yawcam|runclock) shift;exec bash "$u/$cmd/replay.sh" "${@:-verify}";;
esac
source "$q/cpu.sh"
grade(){
  local src=$1 dest=$2
  local rc=0 pid tag
  local -a ids=()
  for tag in edge over fresh;do
    job grade "$src/实跑$tag" "$tag" "$dest/评估$tag" &
    ids+=("$!")
  done
  for pid in "${ids[@]}";do wait "$pid" || rc=$?;done
  if ((rc));then return "$rc";fi
  for tag in edge over fresh;do
    diff -qr "$q/评估$tag" "$dest/评估$tag"
  done
  job pair "$src" "$dest/边界.csv"
  cmp "$dest/边界.csv" "$q/边界.csv"
  job queue matrix "$dest/调度"
  job proof "$q/实测" "$dest/处理"
  for folder in 处理 调度;do diff -qr "$q/$folder" "$dest/$folder";done
  echo 'MATCH 96 episodes, 40 queues, deadline pair and camera clocks'
}
case "$cmd" in
 summary) cat "$q/巡检对照.md";;
 sequence|schedule|dispatch|plan|screen|auto) job queue "$@";;
 relay)
    dest=${2:?new directory}
    [[ "$dest" = /* && ! -L $dest && ! -e $dest ]] || exit 2
    mkdir -- "$dest"
    job longqueue "$dest/队列" "$q/延长/逐对.csv"
    job longreport "$dest/队列" "$dest/核对"
    "$py" -c 'from pathlib import Path;import sys,json;sys.exit(0 if json.loads(Path(sys.argv[1]).read_text())["state"]=="COMPLETED" else 3)' "$dest/核对/summary.json";;
 verify) "$py" -B "$q/verify.py";;
 view) dest=$(mktemp -d);trap 'rm -rf -- "$dest"' EXIT
    job view "$q" "$dest/view.html"
    cmp "$dest/view.html" "$q/连续时钟.html";;
 restore) job recover restore "$o";;
 check) dest=$(mktemp -d);trap 'rm -rf -- "$dest"' EXIT;grade "$q" "$dest";;
 check-relay)
    dest=$(mktemp -d);trap 'rm -rf -- "$dest"' EXIT
    job endurance "$q/长测" "$dest/延长"
    job cyclecheck "$dest/循环"
    job routes "$dest/跨版.csv"
    cmp "$q/跨版.csv" "$dest/跨版.csv"
    diff -qr "$q/循环" "$dest/循环"
    diff -qr "$q/延长" "$dest/延长"
    cmp "$q/处理/逐对.csv" "$q/连续/clock.csv"
    cmp "$q/延长/逐对.csv" "$q/长队/clock.csv"
    job runclock_report "$q/连续" "$dest/联合核对"
    job longreport "$q/长队" "$dest/长队核对"
    for folder in 联合核对 长队核对;do diff -qr "$q/$folder" "$dest/$folder";done
    echo 'MATCH continuous 540 and 900 second runs, clock inputs and task decisions';;
 simulate)
    [[ -n ${2:-} && ! -L $2 && ! -e $2 && ${3:-8} =~ ^([1-9]|1[0-6])$ ]] || exit 2
    mkdir -- "$2";dest=$(realpath "$2")
    for tag in edge over fresh; do bash "$q/run.sh" "$tag" "$dest/实跑$tag" "${3:-8}";done
    grade "$dest" "$dest";;
 *) echo 'summary | plan MINUTES [V702] | screen MINUTES | auto NEW_DIR MINUTES | relay NEW_ABS_DIR | schedule fresh | sequence V702=over | dispatch NEW_DIR V702=edge | verify | check | check-relay | simulate NEW_DIR | restore | view | brake | yawcam | runclock | clock NEW_ABS_DIR | long-clock NEW_ABS_DIR | prior' >&2;exit 2;;
esac
