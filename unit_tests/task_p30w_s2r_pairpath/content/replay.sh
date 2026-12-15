#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_pairpath/content"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false MUJOCO_GL=egl
case ${1:-verify} in
verify)
  sha256sum --quiet -c "$t/SHA256SUMS"
  work=$(mktemp -d -p "$t")
  trap 'rm -r -- "$work"' EXIT
  "$py" -B -m s2r_pairpath.repeated "$work/check"
  diff -qr "$t/正式" "$work/check"
  echo 'MATCH repeated'
  ;;
run) exec "$py" -B -m s2r_pairpath.repeated "${2:?new folder}" ;;
*) exit 2 ;;
esac
