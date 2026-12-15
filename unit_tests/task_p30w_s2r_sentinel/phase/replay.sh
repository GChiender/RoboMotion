#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source unit_tests/task_p30w_s2r_reserve/rr/env.sh
x="$PWD/unit_tests/task_p30w_s2r_sentinel/phase"
tmp=$(mktemp -d "$x/check.XXXXXXXX")
"$py" -B -m s2r_sentinel.phase_audit "$main" "$cc" "$tmp/正式"
diff -qr -x 相对时移.md "$x/正式" "$tmp/正式"
echo "MATCH 8 historical windows, 9216 anchors, 8614 CSV data rows, JSON receipt"
echo "$tmp"
