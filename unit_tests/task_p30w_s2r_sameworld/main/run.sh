#!/usr/bin/env bash
set -eu
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
source unit_tests/task_p30w_s2r_continuum/main/cpu.sh
dest=$1;shift
[[ "$dest" == /* ]] || exit 2
mkdir -p "$dest/日志"
for job in "$@";do
  arm=${job%/*};site=${job#*/}
  [[ "$arm" =~ ^(normal|before|after|copy|contact)$ && "$site" =~ ^V7(0[1-9]|[12][0-9]|3[0-2])$ ]] || exit 2
  log=$dest/日志/${arm}_$site.log
  [[ ! -e $log && ! -e "$dest/$arm/$site" ]] || exit 3
  set -o noclobber
  rc=0
  "$HOME/miniconda3/envs/p30-sim2sim/bin/python" -Bum s2r_sameworld.campaign "$dest/$arm/$site" "$site" "$arm" >"$log" 2>&1 || rc=$?
  echo "$rc" >"$log.rc"
  echo "$arm $site $rc $(date -u +%T)"
  if ((rc));then tail -5 "$log";exit "$rc";fi
done
