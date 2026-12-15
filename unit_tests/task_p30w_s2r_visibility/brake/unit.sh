#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
runner="${P30W_TEST_RUNNER:-unit_test_line.py}"
d=$(python3 "$runner" --root "$t" --task braking --phase "$1" -- "$py" -B -m unittest discover -v -s "${2:-$t}" -p "test*.py") || { cat "$d/stderr.log";exit 1; }
cat "$d/stderr.log"
