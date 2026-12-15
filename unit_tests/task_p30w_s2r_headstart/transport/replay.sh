#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
taskset -pc 28,29 $$ >/dev/null
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" MUJOCO_GL=disable HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGCHAIN_TRACING_V2=false LANGSMITH_TRACING=false OPENCV_OPENCL_RUNTIME=disabled
t="$PWD/unit_tests/task_p30w_s2r_headstart/transport"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
cpu="$HOME/miniconda3/envs/isaaclab/bin/python"
if [[ -e "$t/SHA256SUMS" ]];then sha256sum --quiet -c "$t/SHA256SUMS";fi
build() {
  mkdir "$2"
  "$py" -Bu -m s2r_headstart.transport_profile "$2"
  "$py" -Bu -m s2r_headstart.transport_results "$1" "$2"
  "$py" -Bu -m s2r_headstart.transport_note "$2"
}
case ${1:-verify} in
 tests) "$cpu" -B -m unittest discover -v -s "$t" ;;
 measure)
  [[ -n ${2:-} && ! -e $2 && ! -L $2 ]] || exit 2
  mkdir "$2" "$2/测量"
  "$cpu" -Bu -m s2r_headstart.transport_bench "$2/测量"
  "$cpu" -Bu -m s2r_headstart.transport_floor "$2/测量"
  build "$2/测量" "$2/正式"
  "$cpu" -B "$t/check.py" "$2";;
 verify)
  "$cpu" -B -m unittest discover -v -s "$t"
  tmp=$(mktemp -d -p "$t")
  trap 'rm -r -- "$tmp"' EXIT
  build "$t/测量" "$tmp/out"
  diff -qr "$tmp/out" "$t/正式"
  "$cpu" -B "$t/check.py" "$t"
  echo "MATCH transport";;
 *) exit 2;;
esac
