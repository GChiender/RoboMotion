#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false MUJOCO_GL=egl
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_waitstation"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
job(){ "$py" -Bu -m "s2r_waitstation.$1" "${@:2}"; }
mode=${1:-summary}
case "$mode" in
 summary) cat "$q/到站等候.md";;
 dispatch|replay-queue) shift;job agent "$mode" ok "$@";;
 fault|fault-replay) shift; [[ $mode == fault ]] && how=dispatch || how=replay-queue;job agent "$how" "$@";;
 prior) shift;exec bash Tools/p30w_motion/s2r_wheelhold/replay.sh "$@";;
 edge|load|sign) shift;exec bash "$u/$mode/replay.sh" "$@";;
 verify) "$py" -B "$q/verify.py" --local;;
 restore) job recover restore "$o";;
 check|simulate)
   work=$(mktemp -d)
   trap 'rm -r -- "$work"' EXIT
   n=${2:-8}
   [[ $n =~ ^([1-9]|1[0-6])$ ]] || exit 2
   src="$q/试验"
   if [[ $mode == simulate ]];then
      src="$work/试验"
      job batch "$src" "$n" all
      "$py" -Bu - "$src" <<'PY'
from s2r_waitstation.light import LIGHT
from s2r_waitstation.testview import verify_mode
import sys,subprocess
for k,s in LIGHT:
    # Each camera comparison owns its process and uses the corresponding scoring rule.
    subprocess.run([sys.executable,'-Bu','-m','s2r_waitstation.optics',sys.argv[1],k,s],check=True)
PY
   fi
   job audit "$src" "$work/评估" "$n" check
   diff -qr "$work/评估" "$q/评估"
   echo "MATCH $mode";;
 *) echo "summary | dispatch | replay-queue | fault | fault-replay | edge | load | sign | verify | restore | check | simulate | prior" >&2;exit 2;;
esac
