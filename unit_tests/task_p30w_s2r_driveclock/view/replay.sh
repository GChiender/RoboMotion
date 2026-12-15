#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_driveclock/view"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/Tools/p30w_motion"
suite=(/usr/bin/python3 -B -m unittest discover -v -s "$t")
case "${1:-verify}" in
  red|green|regression)
    /usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$t" --task task_view --phase "$1" -- "${suite[@]}" "${@:2}"
    ;;
  verify)
    sha256sum -c "$t/SHA256SUMS"
    "${suite[@]}"
    ;;
  *) exit 2 ;;
esac
