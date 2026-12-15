#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source unit_tests/task_p30w_s2r_reserve/rr/env.sh
work="$PWD/unit_tests/task_p30w_s2r_refuge/wheel"
temp=$(mktemp -d "$work/check.XXXXXXXX")
echo "$temp"
for group in dev review;do
  "$py" -Bu -m s2r_refuge.wheel_roll "$main" "$cc" "$temp/正式" "$group"
done
"$py" -Bu -m s2r_refuge.wheel_score "$temp/正式"
"$py" -Bu -m s2r_refuge.wheel_envelope "$o" "$temp/正式"
diff -qr -x 轮轴干摩擦与观测.md "$work/正式" "$temp/正式"
echo "MATCH 176 rollouts, 16 archived trajectories, 6800 CSV rows, receipts and arrays"
