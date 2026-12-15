#!/usr/bin/env bash
set -euo pipefail
umask 077
taskset -pc 26,27 $$ >/dev/null
export MUJOCO_GL=disable
cd "$(dirname "$0")/../../.."
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGCHAIN_TRACING_V2=false LANGSMITH_TRACING=false
t="$PWD/unit_tests/task_p30w_s2r_headstart/slip"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
case "${1:-verify}" in
 red|green|regression)
  exec /usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$t" --task task_p30w_s2r_headstart --phase "$1" -- "$py" -B -m unittest discover -v -s "$(realpath "${2:-$t}")" -p "${3:-test*.py}" ;;
 run) "$py" -Bu -m s2r_headstart.slip_run "${2:?new directory}" ;;
 verify)
  sha256sum --quiet -c "$t/SHA256SUMS"
  "$py" -B "$t/check.py"
  "$py" -B -m unittest discover -v -s "$t"
  tmp=$(mktemp -d -p "$t")
  trap 'rm -r -- "$tmp"' EXIT
  bash "$t/replay.sh" run "$tmp/out"
  diff -qr "$tmp/out" "$t/正式"
  echo 'MATCH slip';;
 *) exit 2;;
esac
