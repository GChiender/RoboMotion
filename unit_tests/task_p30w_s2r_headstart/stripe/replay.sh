#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
taskset -pc 12-15 $$ >/dev/null
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" MUJOCO_GL=disable HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGCHAIN_TRACING_V2=false LANGSMITH_TRACING=false OPENCV_OPENCL_RUNTIME=disabled
t="$PWD/unit_tests/task_p30w_s2r_headstart/stripe"
py="$HOME/miniconda3/envs/isaaclab/bin/python"
if [[ -e "$t/SHA256SUMS" ]];then sha256sum --quiet -c "$t/SHA256SUMS";fi
case ${1:-verify} in
 tests) "$py" -B -m unittest discover -v -s "$t" ;;
 verify)
  "$py" -B -m unittest discover -v -s "$t"
  tmp=$(mktemp -d -p "$t")
  trap 'rm -r -- "$tmp"' EXIT
  "$py" -Bum s2r_headstart.stripe_results "$t/测量" "$tmp"
  "$py" -Bum s2r_headstart.stripe_note "$tmp"
  diff -qr "$tmp" "$t/正式"
  cmp "$t/summary.json" "$tmp/summary.json"
  "$py" -B "$t/check.py" "$t"
  echo "MATCH stripe";;
 *) exit 2;;
esac
