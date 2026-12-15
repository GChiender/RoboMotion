#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
taskset -pc 24-27 $$ >/dev/null
t="$PWD/unit_tests/task_p30w_s2r_sameworld/dynamics"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
case "${1:-verify}" in
 red|green|regression)
 exec /usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$t" --task task_dynamics --phase "$1" -- "$py" -B -m unittest discover -s "${3:-$t}" -p "${2:-test*.py}" -v ;;
 run)
 "$py" -Bum s2r_sameworld.dynamics_run "${2:?new directory}"
 "$py" -Bum s2r_sameworld.dynamics_extra "${2}" ;;
 summarize)
 "$py" -Bum s2r_sameworld.dynamics_summary "${2:?existing tables}" ;;
 verify)
 sha256sum --quiet -c "$t/SHA256SUMS"
 "$py" -B -m unittest discover -s "$t" -v
 tmp=$(mktemp -d -p "$t")
 trap 'rm -r -- "$tmp"' EXIT
 bash "$t/replay.sh" run "$tmp/out"
 bash "$t/replay.sh" summarize "$tmp/out"
 diff -qr "$tmp/out" "$t/正式"
 echo 'MATCH replay and summary' ;;
 *)exit 2;;
esac
