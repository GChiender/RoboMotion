#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source unit_tests/task_p30w_s2r_reserve/rr/env.sh
x="$PWD/unit_tests/task_p30w_s2r_vantage/contact"
runner="${P30W_TEST_RUNNER:-unit_test_line.py}"
d=$(python3 "$runner" --root "$x" --task contact --phase "$1" -- "$py" -B -m unittest discover -v -s "${2:-$x}" -p 'test*.py') || { cat "$d/stderr.log";exit 1; }
echo "$d"
cat "$d/stderr.log"
