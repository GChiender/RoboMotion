#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source unit_tests/task_p30w_s2r_reserve/rr/env.sh
dest=${1:?new output directory}
test ! -e "$dest"
"$py" -Bu -m s2r_blind.rear_roll "$main" "$cc" "$dest"
"$py" -Bu -m s2r_blind.rear_score "$dest"
"$py" -Bu -m s2r_blind.rear_geo "$o" "$main" "$cc" "$dest/几何"
