#!/usr/bin/env bash
set -euo pipefail
umask 077
taskset -pc 4-7 $$ >/dev/null
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGCHAIN_TRACING_V2=false LANGSMITH_TRACING=false
t="$PWD/unit_tests/task_p30w_s2r_continuum/brake"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
case "${1:-verify}" in
 red|green|regression)
  exec /usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$t" --task task_p30w_s2r_continuum --phase "$1" -- "$py" -B -m unittest discover -v -s "$(realpath "${2:-$t}")" -p "${3:-test*.py}" ;;
 run) "$py" -Bu -m s2r_continuum.brake_run "${2:?new directory}" ;;
 verify)
  sha256sum --quiet -c "$t/SHA256SUMS"
  "$py" -B -m unittest discover -v -s "$t"
  tmp=$(mktemp -d -p "$t")
  trap 'rm -r -- "$tmp"' EXIT
  bash "$t/replay.sh" run "$tmp/out"
  diff -qr "$tmp/out" "$t/正式"
  "$py" -B "$t/check.py"
  echo 'MATCH brake';;
 *) exit 2;;
esac
