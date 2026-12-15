#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_impulse/echo"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
case "${1:-verify}" in
 red|green|regression)
    exec /usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$t" --task task_echo --phase "$1" -- "$py" -B -m unittest discover -v -s "${2:-$t}" "${@:3}" ;;
 verify)
    sha256sum --quiet -c "$t/SHA256SUMS"
    "$py" -B -m unittest discover -v -s "$t"
    tmp=$(mktemp -d)
    trap 'rm -rf -- "$tmp"' EXIT
    "$py" -Bu -m s2r_impulse.echo_run "$tmp/out"
    "$py" -Bu -m s2r_impulse.echo_phase "$tmp/out"
    "$py" -Bu -m s2r_impulse.echo_direction "$tmp/out"
    diff -qr -x 报告.md "$t/正式" "$tmp/out"
    echo 'MATCH raw packets, events and summary' ;;
 *) exit 2 ;;
esac
