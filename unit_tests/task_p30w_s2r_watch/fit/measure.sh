#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
out=${1:?need new path}
test ! -e "$out"
"$py" -Bu -m s2r_watch.fit_support "$o" "$main" "$cc" "$out"
"$py" -Bu -m s2r_watch.fit_roll "$main" "$cc" "$out"
"$py" -Bu "$work/check_hip.py" "$o" "$main" "$cc" "$out"
