#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_sameworld"
q="$u/main"
o='$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z'
job(){ "$py" -Bu -m "s2r_sameworld.$1" "${@:2}"; }
cmd=${1:-summary}
case "$cmd" in
 prior) shift;exec bash Tools/p30w_motion/s2r_continuum/replay.sh "$@";;
 dynamics|history) shift;exec bash "$u/$cmd/replay.sh" "${@:-verify}";;
esac
source unit_tests/task_p30w_s2r_continuum/main/cpu.sh
case "$cmd" in
 summary) cat "$q/对照摘要.json";;
 screen) shift;job queue "$@";;
 auto) [[ $# == 2 ]];job forecast "$2";;
 replay) [[ $# -ge 2 ]];dir=$2;shift 2;job queue "$@" --out "$dir";;
 check) bash "$q/check.sh";;
 verify) "$py" -B "$q/verify.py";;
 restore) job recover restore "$o";;
 view) echo "$q/同图接续.html";;
 physics) [[ $# == 3 ]];bash "$q/continuous.sh" "$2" "$3";job audit single "$2/$3";;
 *) echo 'summary | screen [V702] [--reserve 10] | auto NEW_ABS_DIR | replay NEW_ABS_DIR [V702] | physics NEW_ABS_DIR normal/V702 | check | verify | view | restore | dynamics | history | prior' >&2;exit 2;;
esac
