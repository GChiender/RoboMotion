#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
a="$PWD/unit_tests/task_p30w_s2r_newaisle/atlas"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
case ${1:-verify} in
 red|green|regression)
    exec /usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$a" --task task_atlas --phase "$1" -- "$py" -B -m unittest discover -v -s "${2:-$a}";;
 verify|preview)
    if [[ ${1:-verify} == verify ]];then sha256sum --quiet -c "$a/SHA256SUMS";fi
    tmp=$(mktemp -d)
    trap 'rm -rf -- "$tmp"' EXIT
    "$py" -B -m unittest discover -s "$a" -v
    "$py" -B "$a/test_atlas.py" "$tmp"
    node "$a/atlas.mjs" "$tmp/fixture.html" "${2:-$tmp}" fixture;;
 *) exit 2;;
esac
