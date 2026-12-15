#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_mapshift"
q="$u/main"
o='$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z'
job(){ "$py" -Bu -m "s2r_mapshift.$1" "${@:2}"; }
cmd=${1:-summary}
source unit_tests/task_p30w_s2r_continuum/main/cpu.sh
case "$cmd" in
 patrol) shift;job agent "$@" ;;
 summary) cat "$q/评估/分组.csv" ;;
 view) job view "$q" ;;
 restore) job recover restore "$o" ;;
 verify) "$py" -B "$q/verify.py" ;;
 check) dest=$(mktemp -d);job score "$dest/评估" "${2:-8}";job overrun "$dest/评估";diff -qr "$q/评估" "$dest/评估";job residual "$q/角差" "${2:-8}" verify;echo "主矩阵和实录角差复算一致" ;;
 *) echo 'summary | view | patrol [auto|all|场地] [--mode pair|all|stable|late|reopen|stale|blink|drift|blind|jitter] | check | verify | restore' >&2; exit 2 ;;
esac
