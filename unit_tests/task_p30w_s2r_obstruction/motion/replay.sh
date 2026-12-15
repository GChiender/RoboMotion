#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
taskset -pc 24-27 $$ >/dev/null
t="$PWD/unit_tests/task_p30w_s2r_obstruction/motion"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
case "${1:-verify}" in
 red|green|regression)
 exec /usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$t" --task task_motion --phase "$1" -- "$py" -B -m unittest discover -s "${3:-$t}" -p "${2:-test*.py}" -v ;;
 run)
 out="${2:?new directory}"
 "$py" -Bum s2r_obstruction.motion_run "$out"
 "$py" -Bum s2r_obstruction.motion_review "$out" --write
 "$py" -Bum s2r_obstruction.motion_delay_run "$out"
 "$py" -Bum s2r_obstruction.motion_delay_review "$out" --write
 "$py" -Bum s2r_obstruction.motion_credit_run "$out"
 "$py" -Bum s2r_obstruction.motion_credit_review "$out" --write ;;
 compare)
 exec "$py" -Bum s2r_obstruction.motion_repeat ;;
 verify)
 sha256sum --quiet -c "$t/SHA256SUMS"
 "$py" -B -m unittest discover -s "$t" -v
 for study in motion_review motion_delay_review motion_credit_review;do
   "$py" -Bum "s2r_obstruction.$study" "${2:-$t/正式}"
 done ;;
 *) exit 2;;
esac
