#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_endtour"
q="$u/main"
o='$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z'
job(){ "$py" -Bu -m "s2r_endtour.$1" "${@:2}"; }
cmd=${1:-summary}
source unit_tests/task_p30w_s2r_continuum/main/cpu.sh
case "$cmd" in
 patrol) shift;job patrol "$@";;
 atlas) bash "$u/atlas/replay.sh" verify;;
 gallery) echo "$q/环境地图册.html";;
 certify) job certify;;
 summary) cat "$q/评估/汇总.json";;
 screen) shift;job queue "$@";;
 auto) [[ $# == 2 ]];job queue --out "$2";;
 replay) [[ $# == 3 ]];job queue --out "$2" "$3";;
 physics) [[ $# == 3 && $2 == /* && ! -e $2 && ! -L $2 ]];bash "$q/run.sh" "$2" full "$3";;
 check) job merge check "${2:-8}";;
 verify) "$py" -B "$q/verify.py";;
 restore) job recover restore "$o";;
 originals) job vault test;;
 view) echo "$q/长程返航.html";;
 clock) job timing cross;;
 motion) bash "$u/motion/replay.sh" verify;;
 prior) shift;exec bash Tools/p30w_motion/s2r_sameworld/replay.sh "$@";;
 *) echo 'summary | patrol [F01|--families 30] [--mode all] [--out NEW_ABS_DIR] | gallery | atlas | certify | screen [V708] [--minutes 15] | auto NEW_ABS_DIR | replay NEW_ABS_DIR V708 | physics NEW_ABS_DIR V702 | check [workers] | verify | clock | motion | view | restore | originals | prior' >&2;exit 2;;
esac
