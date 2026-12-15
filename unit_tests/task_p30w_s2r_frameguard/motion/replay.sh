#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGCHAIN_TRACING_V2=false LANGSMITH_TRACING=false
t="$PWD/unit_tests/task_p30w_s2r_frameguard/motion"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
case "${1:-verify}" in
 red|green|regression)
  exec /usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$t" --task task_p30w_s2r_frameguard --phase "$1" -- "$py" -B -m unittest discover -v -s "${2:-$t}" ;;
 run) test -n "${2:?new directory}"
  "$py" -Bu -m s2r_frameguard.motion_run "$2"
  "$py" -Bu -m s2r_frameguard.motion_legacy "$2"
  "$py" -Bu -m s2r_frameguard.motion_summary "$2"
  ;;
 verify)
  sha256sum --quiet -c "$t/SHA256SUMS"
  "$py" -B -m unittest discover -v -s "$t"
  tmp=$(mktemp -d)
  trap 'rm -r -- "$tmp"' EXIT
  bash "$t/replay.sh" run "$tmp/out"
  diff -qr -x 报告.md "$tmp/out" "$t/正式"
  echo 'MATCH motion';;
 *) exit 2;;
esac
