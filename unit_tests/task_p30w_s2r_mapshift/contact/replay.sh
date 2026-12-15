#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
taskset -pc 24-27 $$ >/dev/null
t="$PWD/unit_tests/task_p30w_s2r_mapshift/contact"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
case "${1:-verify}" in
 red|green|regression)
 exec /usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$t" --task tests --phase "$1" -- "$py" -B -m unittest discover -s "${3:-$t}" -p "${2:-test*.py}" -v ;;
 run)
 out="${2:?new directory}"
 "$py" -Bum s2r_mapshift.contact_run "$out"
 "$py" -Bum s2r_mapshift.contact_review "$out" --write
 "$py" -Bum s2r_mapshift.contact_virtual "$out"
 "$py" -Bum s2r_mapshift.contact_impulse "$out" ;;
 compare)
 "$py" -Bum s2r_mapshift.contact_repeat ;;
 verify)
 sha256sum --quiet --check "$t/SHA256SUMS"
 "$py" -Bum s2r_mapshift.contact_review "$t/正式"
 "$py" -Bum s2r_mapshift.contact_virtual "$t/正式" --check
 "$py" -Bum s2r_mapshift.contact_impulse "$t/正式" --check ;;
 *) echo 'run NEW | compare | verify | regression' >&2; exit 2 ;;
esac
