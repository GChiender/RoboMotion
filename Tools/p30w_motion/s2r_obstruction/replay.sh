#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_obstruction"
q="$u/main"
o='$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z'
job(){ "$py" -Bu -m "s2r_obstruction.$1" "${@:2}"; }
cmd=${1:-summary}
source unit_tests/task_p30w_s2r_continuum/main/cpu.sh
case "$cmd" in
 patrol) shift;job agent "$@" ;;
 summary) cat "$q/评估/分组.csv" ;;
 view) job view "$q" ;;
 restore) job recover restore "$o" ;;
 verify) "$py" -B "$q/verify.py" ;;
 check) dest=$(mktemp -d);job review "$dest/评估" "${2:-8}";diff -qr "$q/评估" "$dest/评估";echo "逐表复核一致" ;;
 *) echo 'summary | view | patrol [auto|all|场地号] [--mode detour|normal|blocked|isolated|occluded|reject|all] [--out 新目录] | check | verify | restore' >&2;exit 2 ;;
esac
