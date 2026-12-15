#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_driveclock/spec"
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
case "${1:-verify}" in
  red|green|regression)
    /usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$t" --task task_spec --phase "$1" -- "$py" -B -m unittest discover -v -s "${2:-$t}"
    ;;
  verify)
    sha256sum -c "$t/SHA256SUMS"
    "$py" -B -m unittest discover -v -s "$t"
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    "$py" -B -m s2r_driveclock.spec "$tmp"
    diff -qr -x 报告.md "$t/正式" "$tmp"
    ;;
  *) exit 2 ;;
esac
