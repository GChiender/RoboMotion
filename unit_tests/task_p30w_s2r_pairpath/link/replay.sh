#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
a="$PWD/unit_tests/task_p30w_s2r_pairpath/link"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
case ${1:-verify} in
 red|green|regression) exec /usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$a" --task task_link --phase "$1" -- "$py" -B -m unittest discover -v -s "${2:-$a}";;
 run) exec "$py" -Bu -m s2r_pairpath.link_run "${2:?new directory}";;
 verify)
    sha256sum --quiet -c "$a/SHA256SUMS"
    "$py" -B -m unittest discover -v -s "$a"
    tmp=$(mktemp -d)
    trap 'rm -rf -- "$tmp"' EXIT
    "$py" -Bu -m s2r_pairpath.link_run "$tmp/out"
    diff -qr -x 报告.md "$a/正式" "$tmp/out"
    echo 'MATCH link';;
 *) exit 2;;
esac
