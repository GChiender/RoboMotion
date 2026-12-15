#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_firstdiv"
q="$u/main"
o='$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z'
job(){ "$py" -Bu -m "s2r_firstdiv.$1" "${@:2}"; }
cmd=${1:-summary}
source unit_tests/task_p30w_s2r_continuum/main/cpu.sh
case "$cmd" in
 patrol) shift;job agent "$@" ;;
 summary) cat "$q/余量/区间.csv" ;;
 view) job view "$q" ;;
 restore) job recover restore "$o" ;;
 verify) "$py" -B "$q/verify.py" ;;
 check) job recheck "${2:-8}" ;;
 *) echo 'summary | view | patrol [auto|all|场地] [--case clear|low|single_clear|single_low|common_clear|common_low|stale|split_low|all] | check | verify | restore' >&2; exit 2 ;;
esac
