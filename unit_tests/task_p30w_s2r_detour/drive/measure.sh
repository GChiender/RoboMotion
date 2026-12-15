#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
out=${1:?need new path}
test ! -e "$out"
"$py" -Bu -m s2r_detour.drive_fit "$main" "$cc" "$out"
"$py" -Bu -m s2r_detour.drive_roll "$main" "$cc" "$out"
