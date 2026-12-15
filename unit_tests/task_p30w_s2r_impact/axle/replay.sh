#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source unit_tests/task_p30w_s2r_reserve/rr/env.sh
x="$PWD/unit_tests/task_p30w_s2r_impact/axle"
copy=$(mktemp -d)
echo "$copy"
p=("$o" "$main" "$cc")
"$py" -Bu -m s2r_impact.axle_roll "${p[@]}" "$copy/search"
"$py" -Bu -m s2r_impact.axle_rank "$copy/search" "$copy/正式"
"$py" -Bu -m s2r_impact.axle_repeat "${p[@]}" "$copy/正式"
"$py" -Bu -m s2r_impact.axle_score "$main" "$cc" "$copy/正式"
"$py" -Bu -m s2r_impact.axle_pair "$copy/正式"
diff -qr -x 后轮.md "$x/正式" "$copy/正式"
echo "MATCH $(find "$copy/正式" -type f |wc -l)"
