#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false MUJOCO_GL=egl
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_wheelhold"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
job(){ "$py" -Bu -m "s2r_wheelhold.$1" "${@:2}"; }
mode=${1:-summary}
case "$mode" in
 dispatch|replay-queue) job dispatch "$@";;
 summary) cat "$q/轮速保持.md";;
 prior) shift;exec bash Tools/p30w_motion/s2r_station/rerun.sh "$@";;
 encoder|mitplant|witness) shift;exec bash "$u/$mode/replay.sh" "$@";;
 restore) job recover restore "$o";;
 verify) "$py" -B "$q/verify.py" --local;;
 motion|check|simulate)
   work=$(mktemp -d)
   trap 'rm -r -- "$work"' EXIT
   n=${2:-8}
   [[ $n =~ ^([1-9]|1[0-6])$ ]] || exit 2
   if [[ $mode == motion ]];then
      job run all "$work/校验" "$n"
      job decay "$work/校验" "$n"
      job decision "$work/校验" "$n"
      diff -qr "$q/校验" "$work/校验"
   else
      src="$q/回场"
      if [[ $mode == simulate ]];then
          src="$work/回场"
          job patrol batch "$src" "$n"
      fi
      job audit "$src" "$work/对照" "$n" "$mode"
      diff -qr "$work/对照" "$q/对照"
   fi
   echo "MATCH $mode";;
 *) echo "summary | dispatch | replay-queue | motion | encoder | mitplant | witness | verify | restore | check | simulate | prior" >&2;exit 2;;
esac
