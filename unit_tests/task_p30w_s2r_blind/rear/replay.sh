#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
src="$PWD/unit_tests/task_p30w_s2r_blind/rear"
tmp=$(mktemp -d)
echo "$tmp"
bash "$src/measure.sh" "$tmp/正式"
diff -qr -x 后轮分叉.md "$src/正式" "$tmp/正式"
echo 'MATCH 4608 diagnostic branches plus 96 geometry runs'
