#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
taskset -pc 28-31 $$ >/dev/null
t="$PWD/unit_tests/task_p30w_s2r_obstruction/optic"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
case "${1:-verify}" in
 red|green|regression)
 exec /usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$t" --task task_optic --phase "$1" -- "$py" -B -m unittest discover -s "$t" -p "${2:-test*.py}" -v ;;
 run) exec "$py" -Bum s2r_obstruction.optic_run "${2:?new output directory required}" ;;
 verify)
 sha256sum --quiet -c "$t/SHA256SUMS"
 "$py" -B -m unittest discover -s "$t" -v ;;
 *) exit 1 ;;
esac
