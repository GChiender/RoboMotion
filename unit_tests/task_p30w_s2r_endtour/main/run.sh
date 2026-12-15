#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
source unit_tests/task_p30w_s2r_continuum/main/cpu.sh
dest=$1;arm=$2;site=$3
[[ "$dest" == /* && $arm =~ ^(legacy|cut|full)$ && $site =~ ^V7(0[1-9]|[12][0-9]|3[0-2])$ ]] || exit 2
mkdir -p "$dest/$arm/日志"
log="$dest/$arm/日志/normal_$site.log"
set -C
rc=0
"$HOME/miniconda3/envs/p30-sim2sim/bin/python" -Bum s2r_endtour.drive "$dest/$arm/normal/$site" "$site" "$arm" >"$log" 2>&1 || rc=$?
echo "$rc" > "$log.rc"
echo "$arm $site $rc $(date -u +%T)"
if ((rc));then tail -6 "$log";exit "$rc";fi
