#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
t=$PWD/unit_tests/task_p30w_s2r_endtour/clock
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
p=$HOME/miniconda3/envs/p30-sim2sim/bin/python
taskset -pc 0-3 $$ >/dev/null
case "${1:-verify}" in
  test) /usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$t" --task timing --phase "$2" -- "$p" -B -m unittest discover -v -s "${4:-$t}" -p "${3:-test*.py}" ;;
  freeze) "$p" -Bum s2r_endtour.clock_predict ;;
  source) "$p" -Bum s2r_endtour.clock_inputs ;;
  pilot|review|verify) "$p" -Bum s2r_endtour.clock_review "${1:-verify}" ;;
  *) exit 2 ;;
esac
