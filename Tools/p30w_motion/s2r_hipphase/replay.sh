#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_hipphase"
q="$u/main"
o='$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z'
job(){ "$py" -Bu -m "s2r_hipphase.$1" "${@:2}"; }
cmd=${1:-summary}
source unit_tests/task_p30w_s2r_continuum/main/cpu.sh
case "$cmd" in
 patrol) shift;job agent "$@" ;;
 summary) cat "$q/新场评估/分组.csv" "$q/评估/分组.csv" ;;
 view) job view "$q" ;;
 restore) job recover restore "$o" ;;
 verify) "$py" -B "$q/verify.py" ;;
 check) job recheck check "${2:-8}" ;;
 rebuild) job recheck rebuild "${2:-8}" ;;
 *) echo 'summary | view | patrol [auto|new|all|场地] [--arm normal|retry|lag|blink|reopen|late|all] | check | rebuild | verify | restore' >&2; exit 2 ;;
esac
