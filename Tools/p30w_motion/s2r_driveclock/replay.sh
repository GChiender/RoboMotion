#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false MUJOCO_GL=egl
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_driveclock"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
job(){ "$py" -Bu -m "s2r_driveclock.$1" "${@:2}"; }
mode=${1:-summary}
case "$mode" in
 summary) cat "$q/轮驱时序.md" "$q/时序补充.md";;
 dispatch|replay-queue) shift;job agent "$mode" "$@";;
 prior) shift;exec bash Tools/p30w_motion/s2r_waitstation/replay.sh "$@";;
 admit|patrol|spec|view) shift;exec bash "$u/$mode/replay.sh" "$@";;
 causal)
    work=$(mktemp -d)
    trap 'rm -r -- "$work"' EXIT
    job causal "$q" "$work/因果复核"
    diff -qr "$q/因果复核" "$work/因果复核";;
 atlas) job atlas "$o";;
 verify) "$py" -B "$q/verify.py" --local;;
 restore) job recover restore "$o";;
 simulate)
    n=${2:-4}
    [[ $n =~ ^[1-8]$ ]] || exit 2
    work=$(mktemp -d)
    trap 'rm -r -- "$work"' EXIT
    job metrics "$work/验证" "$n"
    job calibrate "$work/迁移" "$n"
    job rollout "$work/迁移" "$work/整段" "$n"
    for sub in 验证 迁移 整段;do diff -qr "$q/$sub" "$work/$sub";done
    echo "MATCH 8 clips, 4 further turns, frozen fit and continuous rollouts";;
 *) echo 'summary | dispatch K603 K615 | replay-queue K610 K603 | prior | causal | atlas | verify | restore | simulate | admit | patrol | spec | view' >&2;exit 2;;
esac
